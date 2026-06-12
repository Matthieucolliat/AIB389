# API FastAPI pour envoyer une image à analyser

import io
import logging
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from starlette.responses import Response

from .config import OUTPUT_DIR
from .pipeline import ImageAnalysisPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AIB389 - Détection & Segmentation",
    description="Envoie une image, récupère le résultat avec masques et bbox.",
    version="1.0.0",
)

# chargé au démarrage pour pas re-télécharger les modèles à chaque requête
pipeline = None


@app.on_event("startup")
def load_models():
    global pipeline
    logger.info("Chargement des modèles...")
    pipeline = ImageAnalysisPipeline()
    logger.info("OK")


@app.get("/")
def root():
    return {
        "message": "API AIB389 - Détection & Segmentation d'images",
        "endpoints": {
            "POST /analyze": "Envoyer une image (champ 'file')",
            "GET /health": "Vérifier que le serveur tourne",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": pipeline is not None,
        "device": pipeline.device if pipeline else None,
    }


@app.post("/analyze", response_model=None)
async def analyze_image(
    file: UploadFile = File(...),
    return_json: bool = False,
) -> Response:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Modèles pas encore chargés")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Faut envoyer une image")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image invalide : {e}") from e

    # un dossier par requête pour pas écraser les résultats
    request_id = uuid.uuid4().hex[:8]
    request_dir = OUTPUT_DIR / f"api_{request_id}"
    request_dir.mkdir(parents=True, exist_ok=True)

    input_path = request_dir / (file.filename or "upload.jpg")
    image.save(input_path)

    try:
        report = pipeline.run(input_path, output_dir=request_dir)
    except Exception as e:
        logger.exception("Erreur analyse")
        raise HTTPException(status_code=500, detail=str(e)) from e

    if return_json:
        return JSONResponse(content=report)

    return FileResponse(
        path=report["output_image"],
        media_type="image/jpeg",
        filename=f"result_{request_id}.jpg",
    )
