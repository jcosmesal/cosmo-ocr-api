"""
Rutas de la API para Cosmo-OCR-Engine.

Define el router de FastAPI para el módulo OCR con el endpoint principal
POST /ocr/v1/extract que recibe imágenes de facturas y retorna datos
estructurados extraídos mediante OCR.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from models.schemas import ErrorResponse, OcrResponse
from services.image_processor import image_processor
from services.ocr_service import ocr_service

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/ocr/v1",
    tags=["OCR — Extracción de Facturas"],
)


@router.post(
    "/extract",
    response_model=OcrResponse,
    status_code=status.HTTP_200_OK,
    summary="Extraer datos de una factura o boleta peruana",
    description=(
        "Recibe una imagen (JPEG, PNG, WEBP, BMP o TIFF) de una factura o boleta y "
        "retorna los datos estructurados: RUC, razón social, fecha, montos e ítems. "
        "Implementa un pipeline de pre-procesamiento con OpenCV y extracción dual "
        "con pytesseract (principal) y EasyOCR (fallback)."
    ),
    responses={
        200: {"model": OcrResponse, "description": "Datos extraídos exitosamente."},
        400: {"model": ErrorResponse, "description": "Archivo inválido o no es una imagen."},
        413: {"model": ErrorResponse, "description": "Archivo demasiado grande."},
        422: {"model": ErrorResponse, "description": "Error de validación en los datos."},
        500: {"model": ErrorResponse, "description": "Error interno durante el procesamiento OCR."},
    },
)
async def extract_invoice_data(
    file: Annotated[
        UploadFile,
        File(description="Imagen de la factura o boleta (JPEG, PNG, WEBP, BMP, TIFF)."),
    ],
) -> OcrResponse:
    """Endpoint principal de extracción OCR de facturas peruanas.

    Ejecuta el pipeline completo:
    1. Valida tipo MIME y tamaño del archivo.
    2. Lee los bytes del archivo de forma asíncrona.
    3. Pre-procesa la imagen con OpenCV (escala de grises, filtro,
       umbralización adaptativa, corrección de sesgo).
    4. Extrae texto con pytesseract; si la confianza es baja usa EasyOCR.
    5. Aplica RegEx para localizar RUC, fechas, montos e ítems.
    6. Retorna un OcrResponse estructurado.

    Args:
        file: Archivo de imagen subido mediante multipart/form-data.

    Returns:
        OcrResponse con los datos estructurados de la factura.

    Raises:
        HTTPException 400: Si el archivo no es una imagen válida o está corrupto.
        HTTPException 413: Si el archivo supera el límite de tamaño configurado.
        HTTPException 500: Si ocurre un error inesperado durante el procesamiento.
    """
    # ── 1. Validar tipo MIME ──────────────────────────────────────────────
    try:
        image_processor.validar_tipo_archivo(file.content_type)
    except ValueError as exc:
        logger.warning("Archivo rechazado por tipo MIME: %s | %s", file.content_type, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    # ── 2. Leer bytes de forma asíncrona ──────────────────────────────────
    try:
        raw_bytes = await file.read()
    except Exception as exc:
        logger.error("Error leyendo el archivo subido: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No se pudo leer el archivo. Intente nuevamente.",
        ) from exc
    finally:
        await file.close()

    # ── 3. Validar tamaño ────────────────────────────────────────────────
    try:
        image_processor.validar_tamaño_archivo(len(raw_bytes))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc

    # ── 4. Pre-procesar imagen o PDF ────────────────────────────────────
    try:
        img_pil, img_np = await image_processor.procesar(raw_bytes, file.content_type)
    except ValueError as exc:
        logger.warning("Error al pre-procesar imagen '%s': %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error("Error inesperado en pre-procesamiento: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno durante el pre-procesamiento de la imagen.",
        ) from exc

    # ── 5 & 6. Extraer y estructurar datos OCR ───────────────────────────
    try:
        resultado: OcrResponse = await ocr_service.extraer(img_pil, img_np)
    except Exception as exc:
        logger.error(
            "Error en extracción OCR para '%s': %s", file.filename, exc, exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno durante la extracción OCR. Verifique los logs.",
        ) from exc

    logger.info(
        "Extracción exitosa | archivo: %s | motor: %s | confianza: %.2f | RUC: %s",
        file.filename,
        resultado.motor_ocr,
        resultado.confianza or 0.0,
        resultado.ruc or "N/A",
    )
    return resultado


@router.get(
    "/health",
    summary="Health check del módulo OCR",
    status_code=status.HTTP_200_OK,
    include_in_schema=True,
)
async def health_check() -> dict[str, str]:
    """Verifica que el módulo OCR está operativo.

    Returns:
        Diccionario con el estado del servicio.
    """
    return {"status": "ok", "modulo": "ocr"}
