"""
Módulo de configuración central para Cosmo-OCR-Engine.

Utiliza pydantic-settings para gestionar variables de entorno de forma
tipada y segura. Carga automáticamente desde el archivo .env o el entorno
del contenedor Docker.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuración global de la aplicación.

    Attributes:
        APP_NAME: Nombre del microservicio.
        APP_VERSION: Versión actual de la API.
        ENV: Entorno de ejecución (development | production).
        DEBUG: Activa logs detallados cuando es True.
        CORS_ORIGINS: Lista de orígenes permitidos para CORS (separados por coma).
        TESSERACT_CMD: Ruta absoluta al ejecutable de Tesseract dentro del contenedor.
        TESSERACT_LANG: Idiomas de Tesseract a utilizar (español + inglés).
        EASYOCR_GPU: Habilita GPU para EasyOCR (False en CPU-only).
        MAX_UPLOAD_SIZE_MB: Tamaño máximo permitido del archivo en megabytes.
    """

    APP_NAME: str = "Cosmo-OCR-Engine"
    APP_VERSION: str = "1.0.0"
    ENV: str = "development"
    DEBUG: bool = False

    # CORS — en producción restringe a la URL de Cosmo-ERP (Quarkus)
    CORS_ORIGINS: str = "*"

    # Tesseract
    TESSERACT_CMD: str = "/usr/bin/tesseract"
    TESSERACT_LANG: str = "spa+eng"

    # EasyOCR
    USE_EASYOCR: bool = False
    EASYOCR_GPU: bool = False

    # Validación de archivos
    MAX_UPLOAD_SIZE_MB: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

    @property
    def max_upload_size_bytes(self) -> int:
        """Convierte el límite de tamaño de MB a bytes.

        Returns:
            Tamaño máximo en bytes derivado de MAX_UPLOAD_SIZE_MB.
        """
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def cors_origins_list(self) -> list[str]:
        """Parsea la cadena de orígenes CORS en una lista.

        Returns:
            Lista de strings con los orígenes CORS permitidos.
        """
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]


@lru_cache
def get_settings() -> Settings:
    """Retorna la instancia singleton de Settings usando caché LRU.

    El decorador @lru_cache garantiza que la configuración se carga
    una sola vez durante el ciclo de vida de la aplicación.

    Returns:
        Instancia única y cacheada de la clase Settings.
    """
    return Settings()


# Instancia global lista para importar directamente
settings: Settings = get_settings()
