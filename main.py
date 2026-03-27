"""
Punto de entrada principal de Cosmo-OCR-Engine.

Configura la aplicación FastAPI con metadatos, CORS, manejo global de
excepciones y registra todos los routers del proyecto.
"""

import logging
import sys

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import router as ocr_router
from core.config import settings

# ---------------------------------------------------------------------------
# Configuración de logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Factory de la aplicación
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Construye y configura la instancia de FastAPI.

    Returns:
        Instancia de FastAPI completamente configurada con middleware,
        routers y manejadores de excepciones globales.
    """
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Microservicio de OCR para extracción de datos de facturas y boletas "
            "peruanas (SUNAT). Integrado con Cosmo-ERP (Quarkus) vía REST. "
            "Utiliza pytesseract, EasyOCR y OpenCV de forma local sin costos externos."
        ),
        contact={
            "name": "Cosmo-ERP Team",
            "url": "https://github.com/cosmo-erp",
        },
        license_info={
            "name": "MIT",
        },
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ── Middleware CORS ──────────────────────────────────────────────────
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # ── Manejador global de excepciones no controladas ───────────────────
    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        """Captura cualquier excepción no manejada y retorna una respuesta JSON.

        Evita que errores internos expongan stack traces al cliente.

        Args:
            request: Objeto Request de FastAPI.
            exc: Excepción no capturada.

        Returns:
            JSONResponse con código 500 y mensaje genérico.
        """
        logger.error(
            "Excepción no controlada en %s %s: %s",
            request.method,
            request.url.path,
            exc,
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Error interno del servidor. Contacte al equipo de soporte.",
                "codigo": "INTERNAL_SERVER_ERROR",
            },
        )

    # ── Registrar routers ────────────────────────────────────────────────
    application.include_router(ocr_router)

    # ── Eventos del ciclo de vida ────────────────────────────────────────
    @application.on_event("startup")
    async def on_startup() -> None:
        """Ejecutado al iniciar el servidor.

        Muestra la configuración activa y pre-carga componentes costosos.
        """
        logger.info("=" * 60)
        logger.info("  %s v%s — arrancando...", settings.APP_NAME, settings.APP_VERSION)
        logger.info("  Entorno  : %s", settings.ENV)
        logger.info("  Tesseract: %s | Idiomas: %s", settings.TESSERACT_CMD, settings.TESSERACT_LANG)
        logger.info("  EasyOCR GPU: %s", settings.EASYOCR_GPU)
        logger.info("  Max upload: %d MB", settings.MAX_UPLOAD_SIZE_MB)
        logger.info("=" * 60)

    @application.on_event("shutdown")
    async def on_shutdown() -> None:
        """Ejecutado al detener el servidor."""
        logger.info("%s — apagado correctamente.", settings.APP_NAME)

    return application


# ---------------------------------------------------------------------------
# Instancia global de la aplicación (usada por Uvicorn)
# ---------------------------------------------------------------------------

app: FastAPI = create_app()


# ---------------------------------------------------------------------------
# Ruta raíz (ping rápido sin autenticación)
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    """Ruta raíz para verificación rápida de disponibilidad del servicio.

    Returns:
        Mensaje de bienvenida con nombre y versión de la aplicación.
    """
    return {
        "servicio": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "estado": "operativo",
        "docs": "/docs",
    }
