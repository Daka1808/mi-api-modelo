"""
Endpoints:
  GET  /health   -> {"status": "ok"}
  POST /predict  -> recibe una imagen (campo "file") y devuelve la predicción
  GET  /docs     -> documentación interactiva (la genera FastAPI sola)
"""
import io
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

# Nombre exacto del archivo del modelo subido
MODEL_PATH = Path(__file__).parent / "model.onnx"
IMG_SIZE = 224                      # tamaño de entrada del modelo
MAX_UPLOAD_MB = 5                   # límite de tamaño de la foto
UMBRAL_CONFIANZA = 0.60             # bajo este valor se avisa que hay duda

# Mismo orden que sorted(nombres de carpeta) usado en el entrenamiento.
CLASSES = ["battery", "biological", "cardboard", "clothes", "glass",
           "metal", "paper", "plastic", "shoes", "trash"]

# Texto para el usuario: (nombre en español, consejo breve).
INFO = {
    "battery":    ("Pila o batería",
                   "Es un residuo especial. No la botes con la basura común: llévala a un punto limpio o a un contenedor de pilas."),
    "biological": ("Residuo orgánico",
                   "Restos de comida o vegetales. Sirve para compostar."),
    "cardboard":  ("Cartón",
                   "Reciclable. Aplánalo y mantenlo seco y limpio."),
    "clothes":    ("Ropa",
                   "Si está en buen estado, dónala o llévala a un punto de reciclaje textil."),
    "glass":      ("Vidrio",
                   "Reciclable. Enjuaga el envase antes de depositarlo en el contenedor de vidrio."),
    "metal":      ("Metal",
                   "Reciclable (latas, tapas, envases). Enjuágalo antes de depositarlo."),
    "paper":      ("Papel",
                   "Reciclable si está limpio y seco."),
    "plastic":    ("Plástico",
                   "Normalmente reciclable. Enjuágalo y revisa el símbolo de reciclaje del envase."),
    "shoes":      ("Calzado",
                   "Si aún sirve, dónalo. Si no, llévalo a un punto limpio."),
    "trash":      ("Basura no reciclable",
                   "Va a la basura común."),
}

# ---------------------------------------------------------------------------
# Carga del modelo
# ---------------------------------------------------------------------------
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1       # Render Free tiene poca CPU y memoria
SESSION = ort.InferenceSession(str(MODEL_PATH), opts,
                               providers=["CPUExecutionProvider"])
INPUT_NAME = SESSION.get_inputs()[0].name

app = FastAPI(
    title="Clasificador de residuos para reciclaje",
    description=("Sube la foto de un objeto y la API indica de qué tipo de "
                 "residuo se trata. Es una herramienta de apoyo educativo: "
                 "las categorías pueden no coincidir con los contenedores de "
                 "tu comuna."),
    version="1.0.0",
)


def preprocess(raw: bytes) -> np.ndarray:
    """Mismo preprocesamiento que el entrenamiento:
    abrir -> corregir rotación EXIF -> RGB -> resize 224x224 (bilineal)
    -> float32 en formato NCHW con valores 0-255.
    La normalización (media/desv. de ImageNet) ya está DENTRO del modelo ONNX.
    """
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)          # HWC
    return arr.transpose(2, 0, 1)[None, ...]         # 1 x 3 x H x W


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


@app.get("/")
def raiz():
    return {"mensaje": "API de clasificación de residuos. Documentación en /docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413,
                            detail=f"La imagen supera {MAX_UPLOAD_MB} MB.")
    try:
        x = preprocess(raw)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400,
                            detail="El archivo no es una imagen válida (usa JPG o PNG).")

    logits = SESSION.run(None, {INPUT_NAME: x})[0][0]
    probs = softmax(logits.astype(np.float64))
    top = np.argsort(probs)[::-1][:3]

    clase = CLASSES[int(top[0])]
    nombre, consejo = INFO[clase]
    confianza = float(probs[top[0]])

    respuesta = {
        "clase": clase,
        "nombre": nombre,
        "confianza": round(confianza, 4),
        "mensaje": consejo,
        "top3": [{"clase": CLASSES[int(i)],
                  "nombre": INFO[CLASSES[int(i)]][0],
                  "probabilidad": round(float(probs[i]), 4)} for i in top],
    }
    if confianza < UMBRAL_CONFIANZA:
        respuesta["advertencia"] = ("No estoy seguro de esta respuesta. "
                                    "Prueba con otra foto, con mejor luz y el "
                                    "objeto centrado y solo.")
    respuesta["tiempo_servidor_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return respuesta
