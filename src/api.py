"""API FastAPI pour analyser des images via le pipeline."""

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
    description="API locale pour détecter et segmenter des objets dans une image.",
    version="1.0.0",
)

# Pipeline chargé une seule fois au démarrage (modèles en mémoire)
pipeline: ImageAnalysisPipeline | None = None


@app.on_event("startup")
def load_models() -> None:
    global pipeline
    logger.info("Chargement des modèles...")
    pipeline = ImageAnalysisPipeline()
    logger.info("Modèles prêts.")


@app.get("/")
def root() -> dict:
    return {
        "message": "API AIB389 - Détection & Segmentation d'images",
        "endpoints": {
            "POST /analyze": "Envoyer une image (multipart/form-data, champ 'file')",
            "GET /health": "Vérifier l'état du service",
        },
    }


@app.get("/health")
def health() -> dict:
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
    """
    Analyse une image uploadée.

    - Par défaut : retourne l'image annotée (JPEG).
    - Avec `return_json=true` : retourne le rapport JSON + chemin de l'image générée.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Modèles non chargés.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image.")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image invalide : {exc}") from exc

    request_id = uuid.uuid4().hex[:8]
    request_dir = OUTPUT_DIR / f"api_{request_id}"
    request_dir.mkdir(parents=True, exist_ok=True)

    input_path = request_dir / (file.filename or "upload.jpg")
    image.save(input_path)

    try:
        report = pipeline.run(input_path, output_dir=request_dir)
    except Exception as exc:
        logger.exception("Erreur lors de l'analyse")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if return_json:
        return JSONResponse(content=report)

    return FileResponse(
        path=report["output_image"],
        media_type="image/jpeg",
        filename=f"result_{request_id}.jpg",
    )
