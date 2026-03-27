"""
Servicio de extracción de texto OCR para Cosmo-OCR-Engine.

Combina dos motores OCR (pytesseract y EasyOCR) y aplica expresiones regulares
para localizar datos clave de facturas y boletas peruanas (SUNAT).
"""

import asyncio
import logging
import re
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Optional

try:
    import easyocr
except ImportError:
    easyocr = None
import numpy as np
import pytesseract
from PIL import Image

from core.config import settings
from models.schemas import ItemFactura, OcrResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Patrones RegEx para facturas peruanas (SUNAT)
# ---------------------------------------------------------------------------

# RUC: 11 dígitos. Empiezan con 10, 15, 17 o 20 (estándar Perú). 
# Se busca con puerto opcional para mayor robustez en tickets.
_RUC_PATTERN = re.compile(r"(?:RUC[:\s#]*)?\b((?:10|15|17|20)\d{9})\b", re.IGNORECASE)

# Razón social: línea siguiente a "RUC" o "RAZON SOCIAL"
_RAZON_SOCIAL_PATTERN = re.compile(
    r"(?:RAZ[OÓ]N\s+SOCIAL|EMPRESA|NOMBRE)[:\s]+([A-ZÁÉÍÓÚÑ][^\n]{3,80})",
    re.IGNORECASE,
)

# Fecha: DD/MM/YYYY o YYYY-MM-DD o variantes con guiones
_FECHA_PATTERN = re.compile(
    r"\b(\d{2}[\/\-]\d{2}[\/\-]\d{4}|\d{4}[\/\-]\d{2}[\/\-]\d{2})\b"
)

# Serie y número de comprobante: F001-00001234 | B001-00000001 | E001-00000001
_SERIE_NUMERO_PATTERN = re.compile(
    r"\b([FBE]\d{3}[-\s]\d{6,8})\b", re.IGNORECASE
)

# Moneda: S/ o USD indica el tipo de moneda
_MONEDA_PATTERN = re.compile(r"\b(USD|DOLARES|DÓLARES)\b", re.IGNORECASE)

# Importes monetarios: S/ 1,234.56 | 1234.56 | 1,234
_MONTO_PATTERN = re.compile(
    r"S/[.\s]*(\d{1,3}(?:[,\s]\d{3})*(?:\.\d{2})?)"
    r"|(?<!\d)(\d{1,3}(?:,\d{3})+(?:\.\d{2})?)(?!\d)"
    r"|(?<!\d)(\d+\.\d{2})(?!\d)",
    re.IGNORECASE,
)

# IGV: línea que contiene la etiqueta "IGV" con monto asociado
_IGV_PATTERN = re.compile(
    r"IGV[:\s\(]*(?:18\s*%)?[:\s\)]*(?:S[/.]?\s*)?(\d{1,3}(?:[,\s]\d{3})*(?:\.\d{2})?)",
    re.IGNORECASE,
)

# Total: última ocurrencia de "TOTAL" con monto (más relevante)
_TOTAL_PATTERN = re.compile(
    r"(?:TOTAL\s+A\s+PAGAR|IMPORTE\s+TOTAL|TOTAL)[:\s]*(?:S[/.]?\s*)?(\d{1,3}(?:[,\s]\d{3})*(?:\.\d{2})?)",
    re.IGNORECASE,
)

# Subtotal / OP. GRAVADA
_SUBTOTAL_PATTERN = re.compile(
    r"(?:OP(?:ERACI[OÓ]N)?\s+GRAVADA|SUB\s*TOTAL)[:\s]*(?:S[/.]?\s*)?(\d{1,3}(?:[,\s]\d{3})*(?:\.\d{2})?)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers de parsing
# ---------------------------------------------------------------------------


def _limpiar_monto(raw: str) -> Optional[Decimal]:
    """Convierte una cadena de texto con formato monetario a Decimal.

    Elimina espacios, separadores de miles y normaliza el punto decimal.

    Args:
        raw: Cadena con el monto (ej. "1,234.56" o "1 234,56").

    Returns:
        Decimal con el monto numérico, o None si no se pudo parsear.
    """
    limpio = raw.strip().replace(" ", "").replace(",", "")
    try:
        return Decimal(limpio)
    except InvalidOperation:
        return None


def _extraer_primer_grupo(patron: re.Pattern, texto: str) -> Optional[str]:
    """Busca la primera coincidencia de un patrón y devuelve el grupo 1.

    Args:
        patron: Patrón de expresión regular compilado.
        texto: Texto OCR crudo sobre el que aplicar la búsqueda.

    Returns:
        Cadena del primer grupo capturado, o None si no hay coincidencia.
    """
    match = patron.search(texto)
    return match.group(1).strip() if match else None


def _extraer_ultimo_grupo(patron: re.Pattern, texto: str) -> Optional[str]:
    """Busca todas las coincidencias y devuelve el grupo 1 de la última.

    Útil para extractar el TOTAL que suele aparecer al final del recibo.

    Args:
        patron: Patrón de expresión regular compilado.
        texto: Texto OCR crudo.

    Returns:
        Cadena del grupo 1 de la última coincidencia, o None si no hay.
    """
    matches = list(patron.finditer(texto))
    return matches[-1].group(1).strip() if matches else None


def _extraer_items(texto: str) -> list[ItemFactura]:
    """Intenta extraer líneas de ítems del texto OCR.

    Busca patrones del tipo:
        DESCRIPCIÓN  CANTIDAD  PRECIO_UNIT  SUBTOTAL

    Esta extracción es heurística: las fotos de celular rara vez producen
    tablas perfectamente alineadas, por lo que se basa en columnas numéricas.

    Args:
        texto: Texto OCR completo.

    Returns:
        Lista de ItemFactura con los datos encontrados (puede estar vacía).
    """
    items: list[ItemFactura] = []
    # Patrón simplificado: línea con texto + 1–3 columnas numéricas al final
    patron_item = re.compile(
        r"^(.{3,50}?)\s{2,}(\d+(?:[.,]\d+)?)\s{2,}(\d+(?:[.,]\d+)?)\s{2,}(\d+(?:[.,]\d+)?)$",
        re.MULTILINE,
    )
    for match in patron_item.finditer(texto):
        descripcion, cantidad_str, precio_str, subtotal_str = match.groups()
        items.append(
            ItemFactura(
                descripcion=descripcion.strip(),
                cantidad=_limpiar_monto(cantidad_str),
                precio_unitario=_limpiar_monto(precio_str),
                subtotal=_limpiar_monto(subtotal_str),
            )
        )
    return items


# ---------------------------------------------------------------------------
# Motor EasyOCR (singleton)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _get_easyocr_reader() -> Optional["easyocr.Reader"]:
    """Crea y cachea la instancia de EasyOCR Reader.

    Si easyocr no está instalado o USE_EASYOCR es False, devuelve None.
    """
    if easyocr is None or not settings.USE_EASYOCR:
        return None

    logger.info("Inicializando EasyOCR Reader (primera vez, puede tardar)...")
    return easyocr.Reader(["es", "en"], gpu=settings.EASYOCR_GPU)


# ---------------------------------------------------------------------------
# Clase principal del servicio OCR
# ---------------------------------------------------------------------------


class OcrService:
    """Servicio principal de extracción OCR y parsing de facturas peruanas.

    Estrategia dual:
    1. Intenta pytesseract (rápido, sin estado) sobre la imagen pre-procesada.
    2. Si la confianza de pytesseract es baja, usa EasyOCR como fallback.
    3. Aplica RegEx sobre el texto crudo para estructurar los datos.
    """

    _CONFIANZA_MINIMA_TESSERACT: float = 0.50  # Umbral para activar EasyOCR

    # -----------------------------------------------------------------------
    # Extracción de texto (síncrono — se ejecuta en thread pool)
    # -----------------------------------------------------------------------

    def _extraer_texto_tesseract(self, img_pil: Image.Image) -> tuple[str, float]:
        """Extrae texto con pytesseract y calcula una confianza promedio.

        Usa la configuración PSM 6 (bloque de texto uniforme) que funciona
        bien con documentos bien encuadrados.

        Args:
            img_pil: Imagen PIL pre-procesada.

        Returns:
            Tupla (texto extraído, confianza promedio 0.0–1.0).
        """
        pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

        # Configuración optimizada para facturas
        config = f"--oem 3 --psm 6 -l {settings.TESSERACT_LANG}"

        data = pytesseract.image_to_data(
            img_pil,
            config=config,
            output_type=pytesseract.Output.DICT,
        )

        # Calcular confianza excluyendo palabras vacías (-1)
        confianzas = [c for c in data["conf"] if c != -1]
        confianza = (sum(confianzas) / len(confianzas) / 100) if confianzas else 0.0

        texto = pytesseract.image_to_string(img_pil, config=config)
        logger.debug("Tesseract — confianza: %.2f | chars: %d", confianza, len(texto))
        return texto, confianza

    def _extraer_texto_easyocr(self, img_np: np.ndarray) -> tuple[str, float]:
        """Extrae texto con EasyOCR y calcula confianza ponderada.

        Args:
            img_np: Array NumPy de la imagen (resultado del pre-procesamiento).

        Returns:
            Tupla (texto extraído, confianza promedio ponderada 0.0–1.0).
        """
        reader = _get_easyocr_reader()
        resultados = reader.readtext(img_np, detail=1, paragraph=False)

        if not resultados:
            return "", 0.0

        texto = "\n".join(res[1] for res in resultados)
        # Confianza ponderada por longitud de cada segmento
        total_chars = sum(len(res[1]) for res in resultados)
        if total_chars == 0:
            return texto, 0.0
        confianza = sum(res[2] * len(res[1]) for res in resultados) / total_chars
        logger.debug("EasyOCR — confianza: %.2f | chars: %d", confianza, len(texto))
        return texto, confianza

    # -----------------------------------------------------------------------
    # Extracción de campos estructurados con RegEx
    # -----------------------------------------------------------------------

    @staticmethod
    def _parsear_campos(texto: str) -> dict:
        """Aplica RegEx para extraer los campos clave del texto OCR crudo.

        Args:
            texto: Texto OCR completo (de tesseract o easyocr).

        Returns:
            Diccionario con los campos extraídos (valores pueden ser None).
        """
        moneda = "USD" if _MONEDA_PATTERN.search(texto) else "PEN"

        total_raw = _extraer_ultimo_grupo(_TOTAL_PATTERN, texto)
        igv_raw = _extraer_primer_grupo(_IGV_PATTERN, texto)
        subtotal_raw = _extraer_primer_grupo(_SUBTOTAL_PATTERN, texto)

        return {
            "ruc": _extraer_primer_grupo(_RUC_PATTERN, texto),
            "razon_social": _extraer_primer_grupo(_RAZON_SOCIAL_PATTERN, texto),
            "fecha_emision": _extraer_primer_grupo(_FECHA_PATTERN, texto),
            "serie_numero": _extraer_primer_grupo(_SERIE_NUMERO_PATTERN, texto),
            "moneda": moneda,
            "monto_total": _limpiar_monto(total_raw) if total_raw else None,
            "igv": _limpiar_monto(igv_raw) if igv_raw else None,
            "subtotal": _limpiar_monto(subtotal_raw) if subtotal_raw else None,
            "items": _extraer_items(texto),
        }

    # -----------------------------------------------------------------------
    # Pipeline principal (síncrono — se ejecuta en thread pool)
    # -----------------------------------------------------------------------

    def _ejecutar_extraccion(
        self, img_pil: Image.Image, img_np: np.ndarray
    ) -> OcrResponse:
        """Ejecuta la extracción OCR completa de forma síncrona.

        Intenta primero con pytesseract. Si la confianza es menor que el
        umbral configurado, usa EasyOCR como fallback.

        Args:
            img_pil: Imagen PIL pre-procesada (para pytesseract).
            img_np: Array NumPy pre-procesado (para EasyOCR).

        Returns:
            OcrResponse con todos los campos extraídos y estructurados.
        """
        texto, confianza = self._extraer_texto_tesseract(img_pil)
        motor = "pytesseract"

        # Solo activar fallback si está configurado y el motor está disponible
        if settings.USE_EASYOCR and confianza < self._CONFIANZA_MINIMA_TESSERACT:
            reader = _get_easyocr_reader()
            if reader:
                logger.info(
                    "Confianza de Tesseract baja (%.2f). Activando EasyOCR...", confianza
                )
                texto_easy, confianza_easy = self._extraer_texto_easyocr(img_np)
                if confianza_easy > confianza:
                    texto, confianza = texto_easy, confianza_easy
                    motor = "easyocr"

        campos = self._parsear_campos(texto)

        return OcrResponse(
            **campos,
            texto_crudo=texto,
            confianza=round(float(confianza), 4),
            motor_ocr=motor,
        )

    # -----------------------------------------------------------------------
    # Interfaz asíncrona pública
    # -----------------------------------------------------------------------

    async def extraer(
        self, img_pil: Image.Image, img_np: np.ndarray
    ) -> OcrResponse:
        """Extrae datos de la factura de forma completamente asíncrona.

        Delega el trabajo de CPU al ThreadPoolExecutor para no bloquear
        el event loop de FastAPI.

        Args:
            img_pil: Imagen PIL pre-procesada para pytesseract.
            img_np: Array NumPy pre-procesado para EasyOCR.

        Returns:
            OcrResponse con los datos estructurados de la factura.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._ejecutar_extraccion, img_pil, img_np
        )


# Instancia singleton lista para inyectar en las rutas
ocr_service = OcrService()
