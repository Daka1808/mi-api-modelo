# Clasificador de residuos para reciclaje (API)

API que recibe la **foto de un objeto** y responde a cuál de 10 categorías de residuo corresponde
(pila, orgánico, cartón, ropa, vidrio, metal, papel, plástico, calzado, basura), con un consejo breve para el usuario.

- **Usuario:** una persona que duda de qué tipo de residuo es un objeto, o el encargado de un punto limpio.
- **Decisión que apoya:** en qué contenedor o punto de reciclaje depositar el objeto.
- **Modelo:** MobileNetV2 (transfer learning) entrenado con *Garbage Classification V2* (Kaggle), exportado a **ONNX** y cuantizado a **int8**. En el servidor se usa solo ONNX Runtime.
- **Servicio en Render:** `https://mi-api-modelo-marjorith-rocio1.onrender.com`  (la documentación interactiva está en `/docs`)

> ⚠️ Herramienta de **apoyo educativo**. Puede equivocarse y las categorías pueden no coincidir con los contenedores de cada comuna.

## Cómo usarla

### Desde el navegador
1. Abre `https://mi-api-modelo-marjorith-rocio1.onrender.com/docs`.
2. Entra a **POST /predict** → *Try it out* → elige una foto (JPG o PNG, máx. 5 MB) → *Execute*.

> El plan gratuito de Render se duerme tras 15 minutos sin uso; la primera llamada puede tardar cerca de un minuto.

### Con `curl`
```bash
curl https://mi-api-modelo-marjorith-rocio1.onrender.com/health
curl -X POST https://mi-api-modelo-marjorith-rocio1.onrender.com/predict -F "file=@ejemplos/plastic.jpg"
```

### Con Python
```python
import requests
r = requests.post("https://mi-api-modelo-marjorith-rocio1.onrender.com/predict", files={"file": open("foto.jpg", "rb")})
print(r.json())
```

## Entrada y salida

**Entrada:** una imagen (campo `file`, formato `multipart/form-data`). Se convierte a RGB y se redimensiona a 224×224 píxeles; es el mismo preprocesamiento del entrenamiento.

**Salida (ejemplo):**
```json
{
  "clase": "plastic",
  "nombre": "Plástico",
  "confianza": 0.93,
  "mensaje": "Normalmente reciclable. Enjuágalo y revisa el símbolo de reciclaje del envase.",
  "top3": [{"clase": "plastic", "nombre": "Plástico", "probabilidad": 0.93}, "..."],
  "tiempo_servidor_ms": 41.2
}
```
Si la confianza es menor a 0,60 se agrega un campo `advertencia` pidiendo otra foto.

| Ruta | Método | Descripción |
|---|---|---|
| `/health` | GET | Devuelve `{"status": "ok"}` si el servicio está activo |
| `/predict` | POST | Clasifica la imagen enviada |
| `/docs` | GET | Documentación interactiva (generada por FastAPI) |

## Resultados del modelo (conjunto de prueba)

| Modelo | Tamaño (MB) | Latencia (ms) | Accuracy |
|---|---|---|---|
| Original (PyTorch float32) | COMPLETAR | COMPLETAR | COMPLETAR |
| ONNX float32 | COMPLETAR | COMPLETAR | COMPLETAR |
| ONNX int8 (el que se usa) | COMPLETAR | COMPLETAR | COMPLETAR |

## Contenido del repositorio

| Archivo | Para qué sirve |
|---|---|
| `app.py` | API con FastAPI (`/health`, `/predict`) |
| `model.onnx` | Modelo optimizado |
| `requirements.txt` | Dependencias del servidor |
| `Eva4ML_optimizacion_ONNX.ipynb` | Entrenamiento, exportación a ONNX, cuantización y mediciones |
| `ejemplos/` | Imágenes de prueba (una por clase) |

## Ejecutar en local
```bash
pip install -r requirements.txt
uvicorn app:app --reload
# abrir http://127.0.0.1:8000/docs
```

## Despliegue en Render
1. *New* → **Web Service** → conectar este repositorio, rama `main`.
2. Plan **Free**.
3. **Build Command:** `pip install -r requirements.txt`
4. **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. **Environment:** variable `PYTHON_VERSION` = `3.11.9`
6. *Auto-Deploy* activado: cada cambio en `main` publica una nueva versión.

## Datos y uso responsable 
Dataset público (*Garbage Classification V2*, Kaggle), sin datos personales. No se guardan las imágenes enviadas a la API.

Prueba de despliegue automático en Render.
