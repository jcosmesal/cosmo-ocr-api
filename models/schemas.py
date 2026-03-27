"""
Esquemas Pydantic para Cosmo-OCR-Engine.

Define los modelos de entrada y salida de la API siguiendo el estándar
Pydantic v2, con soporte para facturas de Perú (SUNAT / IGV).
"""

from decimal import Decimal
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Sub-modelos
# ---------------------------------------------------------------------------


class ItemFactura(BaseModel):
    """Representa una línea de ítem dentro de la factura o boleta.

    Attributes:
        descripcion: Descripción del bien o servicio.
        cantidad: Unidades del ítem (puede ser fraccionaria).
        precio_unitario: Precio por unidad sin impuestos.
        subtotal: Total de la línea (cantidad × precio_unitario).
    """

    descripcion: str = Field(
        ...,
        description="Descripción del bien o servicio facturado.",
        examples=["Laptop Dell Inspiron 15"],
    )
    cantidad: Optional[Decimal] = Field(
        None,
        description="Número de unidades del ítem.",
        ge=0,
        examples=[2],
    )
    precio_unitario: Optional[Decimal] = Field(
        None,
        description="Precio unitario sin IGV en soles (PEN).",
        ge=0,
        examples=[Decimal("2500.00")],
    )
    subtotal: Optional[Decimal] = Field(
        None,
        description="Subtotal de la línea (cantidad × precio_unitario).",
        ge=0,
        examples=[Decimal("5000.00")],
    )


# ---------------------------------------------------------------------------
# Respuesta principal
# ---------------------------------------------------------------------------


class OcrResponse(BaseModel):
    """Respuesta completa del endpoint de extracción OCR.

    Contiene todos los campos estructurados extraídos de la imagen de
    la factura o boleta peruana.

    Attributes:
        ruc: RUC del emisor (11 dígitos, validado por SUNAT).
        razon_social: Nombre o razón social de la empresa emisora.
        fecha_emision: Fecha de emisión del comprobante (ISO 8601).
        serie_numero: Serie y número del comprobante (ej. F001-00001234).
        moneda: Moneda del comprobante (PEN por defecto, USD si aplica).
        subtotal: Base imponible antes de IGV.
        igv: Monto del Impuesto General a las Ventas (18 %).
        monto_total: Importe total a pagar incluyendo IGV.
        items: Lista de ítems detallados del comprobante.
        texto_crudo: Texto OCR completo sin procesar (útil para depuración).
        confianza: Puntuación de confianza global del OCR (0.0 – 1.0).
        motor_ocr: Motor OCR utilizado para la extracción principal.
    """

    ruc: Optional[str] = Field(
        None,
        description="RUC del emisor (11 dígitos).",
        pattern=r"^\d{11}$",
        examples=["20100070970"],
    )
    razon_social: Optional[str] = Field(
        None,
        description="Razón social o nombre comercial del emisor.",
        examples=["SUNAT - SUPERINTENDENCIA NACIONAL DE ADUANAS"],
    )
    fecha_emision: Optional[str] = Field(
        None,
        description="Fecha de emisión en formato DD/MM/YYYY o ISO 8601.",
        examples=["15/03/2025"],
    )
    serie_numero: Optional[str] = Field(
        None,
        description="Serie y número del comprobante.",
        examples=["F001-00001234"],
    )
    moneda: str = Field(
        default="PEN",
        description="Código ISO 4217 de la moneda (PEN o USD).",
        examples=["PEN"],
    )
    subtotal: Optional[Decimal] = Field(
        None,
        description="Base imponible antes del IGV.",
        ge=0,
        examples=[Decimal("847.46")],
    )
    igv: Optional[Decimal] = Field(
        None,
        description="Monto del IGV (18 %).",
        ge=0,
        examples=[Decimal("152.54")],
    )
    monto_total: Optional[Decimal] = Field(
        None,
        description="Importe total del comprobante.",
        ge=0,
        examples=[Decimal("1000.00")],
    )
    items: list[ItemFactura] = Field(
        default_factory=list,
        description="Lista de ítems detallados del comprobante.",
    )
    texto_crudo: Optional[str] = Field(
        None,
        description="Texto OCR completo sin procesar para auditoría.",
    )
    confianza: Optional[float] = Field(
        None,
        description="Puntuación de confianza del motor OCR (0.0 – 1.0).",
        ge=0.0,
        le=1.0,
        examples=[0.87],
    )
    motor_ocr: str = Field(
        default="pytesseract",
        description="Motor OCR empleado en la extracción.",
        examples=["pytesseract", "easyocr"],
    )

    @field_validator("ruc")
    @classmethod
    def validar_ruc_peruano(cls, v: Optional[str]) -> Optional[str]:
        """Valida que el RUC sea exactamente 11 dígitos numéricos.

        Args:
            v: Valor del campo RUC recibido.

        Returns:
            El mismo RUC si es válido, o None si el valor es None.

        Raises:
            ValueError: Si el RUC no tiene exactamente 11 dígitos.
        """
        if v is not None and (not v.isdigit() or len(v) != 11):
            raise ValueError("El RUC debe tener exactamente 11 dígitos numéricos.")
        return v


# ---------------------------------------------------------------------------
# Respuesta de error
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    """Modelo estándar para respuestas de error de la API.

    Attributes:
        detail: Descripción técnica del error ocurrido.
        codigo: Código interno de error para el sistema Cosmo-ERP.
    """

    detail: str = Field(..., description="Descripción del error.", examples=["El archivo no es una imagen válida."])
    codigo: str = Field(
        default="OCR_ERROR",
        description="Código interno de error.",
        examples=["INVALID_FILE", "PROCESSING_ERROR", "OCR_ERROR"],
    )
