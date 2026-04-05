# Cosmo-OCR-Engine
# ----------------
Microservicio de visión artificial especializado en la extracción de datos estructurados de facturas y boletas peruanas (SUNAT). Diseñado para alimentar sistemas ERP con **Costo Cero** (sin APIs de pago) utilizando OCR local y pre-procesamiento de imagen avanzado.

## Tecnologías
- **Framework**: FastAPI (Python 3.11+)
- **Imagen**: OpenCV (Pre-procesamiento)
- **OCR**: Pytesseract (Tesseract OCR)
- **PDF**: pdf2image + poppler-utils
- **Validación**: Pydantic v2
- **Despliegue**: Docker + Docker Compose

---

##  Guía de Inicio Rápido

### 1. Requisitos
- Docker y Docker Compose instalados.
- Al menos 2GB de RAM libres para el contenedor.

### 2. Configuración
Copia el archivo de ejemplo y ajusta las variables si es necesario:
```bash
cp .env.example .env
```

### 3. Construcción y Ejecución
Levanta el servicio con Docker Compose. La primera vez descargará las imágenes base y dependencias de sistema:
```bash
docker compose up --build
```

El servicio estará disponible en: **`http://localhost:8005`**

---

##  Endpoints Principales

###  Health Check
Verifica que el servicio esté operativo:
- **GET** `http://localhost:8005/ocr/v1/health`

###  Extracción de Datos (OCR)
Sube una imagen o un PDF para extraer RUC, Fecha, Montos e Ítems.
- **POST** `http://localhost:8005/ocr/v1/extract`
- **Body**: `multipart/form-data`
- **Key**: `file` (Tipo File)

---

##  Ejemplos de Pruebas

### Usando `curl` (Imagen)
```bash
curl -X POST http://localhost:8005/ocr/v1/extract \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/ruta/a/tu/factura.jpg"
```

### Usando `curl` (PDF)
```bash
curl -X POST http://localhost:8005/ocr/v1/extract \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/ruta/a/tu/recibo.pdf"
```

### Usando Bruno (API Client)
1. Crea un request **POST** a `http://localhost:8005/ocr/v1/extract`.
2. En la pestaña **Body**, selecciona **Multipart Form**.
3. Añade un campo llamado **`file`**.
4. Cambia el tipo de `Text` a **`File`** y selecciona tu archivo.
5. Envía la petición.

---

##  Documentación Interactiva (Swagger)
Puedes probar todos los endpoints y ver los esquemas de respuesta directamente en tu navegador:
 **[http://localhost:8005/docs](http://localhost:8005/docs)**

##  Características de Extracción
- **RUC**: Detecta números de 11 dígitos que empiecen con 10, 15, 17 o 20 (opcionalmente precedidos por la etiqueta "RUC").
- **Montos**: Extrae Subtotal, IGV y Total mediante patrones numéricos peruanos (S/., etc.).
- **Items**: Intenta extraer la tabla de productos basándose en estructura de columnas (Experimental).
- **PDF**: Convierte automáticamente la primera página del PDF a imagen de alta resolución (300 DPI) para procesarla.

Jcosme
