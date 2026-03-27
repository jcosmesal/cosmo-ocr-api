"""
Módulo de pre-procesamiento de imágenes para Cosmo-OCR-Engine.

Aplica una cadena de transformaciones con OpenCV para mejorar la calidad
de fotografías tomadas con cámaras de celular antes de pasarlas al motor OCR.
"""

import asyncio
import io
import logging
from typing import Optional

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from pdf2image import convert_from_bytes

from core.config import settings

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Servicio de pre-procesamiento de imágenes usando OpenCV y Pillow.

    Expone un método asíncrono principal (`procesar`) que ejecuta la cadena
    completa de transformaciones en un thread pool para no bloquear el
    event loop de FastAPI.
    """

    # Tipos MIME aceptados como imágenes o documentos válidos
    _ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
        {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff", "application/pdf"}
    )

    # -----------------------------------------------------------------------
    # Entrada / Validación
    # -----------------------------------------------------------------------

    @staticmethod
    def validar_tipo_archivo(content_type: Optional[str]) -> None:
        """Valida que el Content-Type del archivo sea una imagen soportada.

        Args:
            content_type: Valor del encabezado Content-Type del archivo subido.

        Raises:
            ValueError: Si el tipo MIME no está en la lista de permitidos.
        """
        if content_type not in ImageProcessor._ALLOWED_CONTENT_TYPES:
            raise ValueError(
                f"Tipo de archivo no soportado: '{content_type}'. "
                f"Se aceptan: {sorted(ImageProcessor._ALLOWED_CONTENT_TYPES)}"
            )

    @staticmethod
    def validar_tamaño_archivo(size_bytes: int) -> None:
        """Valida que el archivo no exceda el límite de tamaño configurado.

        Args:
            size_bytes: Tamaño del archivo en bytes.

        Raises:
            ValueError: Si el archivo supera el límite MAX_UPLOAD_SIZE_MB.
        """
        if size_bytes > settings.max_upload_size_bytes:
            raise ValueError(
                f"Archivo demasiado grande ({size_bytes / 1_048_576:.1f} MB). "
                f"Límite: {settings.MAX_UPLOAD_SIZE_MB} MB."
            )

    # -----------------------------------------------------------------------
    # Pipeline de pre-procesamiento (operaciones síncronas con OpenCV)
    # -----------------------------------------------------------------------

    @staticmethod
    def _pdf_a_bytes_de_imagen(pdf_bytes: bytes) -> bytes:
        """Convierte la primera página de un PDF a bytes de imagen (JPEG).

        Args:
            pdf_bytes: Contenido binario del archivo PDF.

        Returns:
            Bytes de la imagen resultante (300 DPI para mejor OCR).
        """
        logger.debug("Convirtiendo PDF a imagen...")
        # Convertimos solo la primera página (típico para facturas/tickets)
        paginas = convert_from_bytes(pdf_bytes, first_page=1, last_page=1, dpi=300)
        if not paginas:
            raise ValueError("El PDF no contiene páginas legibles.")
        
        # Guardamos la página en un buffer de bytes como JPEG
        img_buffer = io.BytesIO()
        paginas[0].save(img_buffer, format="JPEG", quality=95)
        return img_buffer.getvalue()

    @staticmethod
    def _bytes_a_cv2(raw_bytes: bytes) -> np.ndarray:
        """Convierte bytes crudos a un array de NumPy compatible con OpenCV.

        Args:
            raw_bytes: Contenido binario de la imagen.

        Returns:
            Array de NumPy con la imagen en formato BGR.

        Raises:
            ValueError: Si los bytes no corresponden a una imagen válida.
        """
        try:
            # Verificación adicional con Pillow antes de pasar a OpenCV
            pil_img = Image.open(io.BytesIO(raw_bytes))
            pil_img.verify()  # Lanza excepción si está corrupta
        except (UnidentifiedImageError, Exception) as exc:
            raise ValueError(f"El archivo está corrupto o no es una imagen válida: {exc}") from exc

        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("OpenCV no pudo decodificar la imagen. Verifique que no esté corrupta.")
        return img

    @staticmethod
    def _redimensionar_si_necesario(img: np.ndarray, max_dimension: int = 2000) -> np.ndarray:
        """Redimensiona la imagen si alguna de sus dimensiones supera el máximo.

        Fotografías de celular de alta resolución pueden ralentizar el OCR.
        Se mantiene la proporción original (aspect ratio).

        Args:
            img: Array de NumPy con la imagen BGR.
            max_dimension: Dimensión máxima permitida en píxeles (ancho o alto).

        Returns:
            Imagen redimensionada si era necesario, o la original intacta.
        """
        alto, ancho = img.shape[:2]
        dimension_mayor = max(alto, ancho)
        if dimension_mayor <= max_dimension:
            return img

        escala = max_dimension / dimension_mayor
        nuevo_ancho = int(ancho * escala)
        nuevo_alto = int(alto * escala)
        logger.debug("Redimensionando imagen de %dx%d a %dx%d", ancho, alto, nuevo_ancho, nuevo_alto)
        return cv2.resize(img, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _convertir_escala_grises(img: np.ndarray) -> np.ndarray:
        """Convierte la imagen de BGR a escala de grises.

        Elimina información de color innecesaria para el OCR y reduce
        el peso computacional de las operaciones siguientes.

        Args:
            img: Array de NumPy con la imagen en color (BGR).

        Returns:
            Array de NumPy con la imagen en escala de grises.
        """
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _eliminar_ruido(img_gris: np.ndarray) -> np.ndarray:
        """Aplica filtro de mediana para eliminar ruido de la imagen.

        El filtro de mediana es efectivo para ruido "sal y pimienta" típico
        de fotografías de documentos tomadas con poca luz.

        Args:
            img_gris: Array NumPy de imagen en escala de grises.

        Returns:
            Imagen filtrada con ruido reducido.
        """
        return cv2.medianBlur(img_gris, 3)

    @staticmethod
    def _umbralizar_adaptativo(img_sin_ruido: np.ndarray) -> np.ndarray:
        """Aplica umbralización adaptativa gaussiana para binarizar la imagen.

        La umbralización adaptativa es superior a la global para documentos
        con iluminación irregular (flash de celular, sombras en los bordes).

        Args:
            img_sin_ruido: Imagen en escala de grises ya filtrada.

        Returns:
            Imagen binarizada (blanco y negro) lista para OCR.
        """
        return cv2.adaptiveThreshold(
            img_sin_ruido,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,  # Tamaño del vecindario (debe ser impar)
            C=2,            # Constante sustraída de la media ponderada
        )

    @staticmethod
    def _corregir_sesgo(img_binaria: np.ndarray) -> np.ndarray:
        """Detecta y corrige el ángulo de inclinación (deskew) de la imagen.

        Usa la Transformada de Hough para detectar líneas horizontales y
        calcula el ángulo de rotación promedio.

        Args:
            img_binaria: Imagen binarizada (blanco y negro).

        Returns:
            Imagen rotada para alinear horizontalmente el texto, o la imagen
            original si no se detectó sesgo significativo.
        """
        # Invertir para que el texto sea blanco sobre fondo negro (HoughLines)
        invertida = cv2.bitwise_not(img_binaria)
        coords = np.column_stack(np.where(invertida > 0))
        if coords.size == 0:
            return img_binaria

        angulo = cv2.minAreaRect(coords)[-1]

        # minAreaRect devuelve ángulos entre -90 y 0; ajustamos
        if angulo < -45:
            angulo = -(90 + angulo)
        else:
            angulo = -angulo

        # Solo corregimos si el sesgo es perceptible (> 0.5°)
        if abs(angulo) < 0.5:
            return img_binaria

        logger.debug("Corrigiendo sesgo de %.2f grados", angulo)
        alto, ancho = img_binaria.shape
        centro = (ancho // 2, alto // 2)
        matriz_rotacion = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        return cv2.warpAffine(
            img_binaria,
            matriz_rotacion,
            (ancho, alto),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    @staticmethod
    def _cv2_a_pil(img_procesada: np.ndarray) -> Image.Image:
        """Convierte un array NumPy de OpenCV a imagen Pillow.

        Pillow es el formato esperado por pytesseract.

        Args:
            img_procesada: Array NumPy resultado del pipeline de OpenCV.

        Returns:
            Imagen en formato PIL.Image.
        """
        return Image.fromarray(img_procesada)

    # -----------------------------------------------------------------------
    # Pipeline público (síncrono y asíncrono)
    # -----------------------------------------------------------------------

    def _ejecutar_pipeline(self, raw_bytes: bytes, content_type: str) -> tuple[Image.Image, np.ndarray]:
        """Ejecuta el pipeline completo de pre-procesamiento de forma síncrona.

        Encadena: PDF conversion (si aplica) → conversión de bytes → redimensionado → 
        escala de grises → eliminación de ruido → umbralización adaptativa → corrección de sesgo.

        Args:
            raw_bytes: Bytes crudos de la imagen subida o PDF.
            content_type: Tipo MIME del archivo.

        Returns:
            Tupla con (imagen PIL para pytesseract, array NumPy para EasyOCR).
        """
        if content_type == "application/pdf":
            raw_bytes = self._pdf_a_bytes_de_imagen(raw_bytes)

        img_bgr = self._bytes_a_cv2(raw_bytes)
        img_bgr = self._redimensionar_si_necesario(img_bgr)
        img_gris = self._convertir_escala_grises(img_bgr)
        img_sin_ruido = self._eliminar_ruido(img_gris)
        img_binarizada = self._umbralizar_adaptativo(img_sin_ruido)
        img_corregida = self._corregir_sesgo(img_binarizada)
        img_pil = self._cv2_a_pil(img_corregida)
        return img_pil, img_corregida

    async def procesar(self, raw_bytes: bytes, content_type: str = "image/jpeg") -> tuple[Image.Image, np.ndarray]:
        """Pre-procesa la imagen de forma asíncrona sin bloquear el event loop.

        Delega el trabajo intensivo de CPU al executor por defecto de asyncio
        (ThreadPoolExecutor) para mantener la API responsiva.

        Args:
            raw_bytes: Bytes crudos de la imagen recibida por la API o PDF.
            content_type: Tipo MIME del archivo.

        Returns:
            Tupla con (imagen PIL para pytesseract, array NumPy para EasyOCR).
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._ejecutar_pipeline, raw_bytes, content_type)


# Instancia singleton lista para inyectar en los servicios
image_processor = ImageProcessor()
