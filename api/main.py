"""FastAPI REST service + static serving for Chest X-Ray Pneumonia CNN."""

from __future__ import annotations

import io
import json
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.pneumonia_cnn.config import ARTIFACTS_DIR, PLOTS_DIR, PROJECT_ROOT
from src.pneumonia_cnn.predict import load_checkpoint, predict_xray_image

app = FastAPI(
    title="Chest X-Ray Pneumonia CNN API",
    description="Calibrated Deep Learning Pneumonia Screening & Grad-CAM Explainability API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLE_DIR = PROJECT_ROOT / "sample_xrays"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

if PLOTS_DIR.exists():
    app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")
if SAMPLE_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLE_DIR)), name="samples")


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> Dict[str, Any]:
    report_path = ARTIFACTS_DIR / "metrics_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=503, detail="Model not trained yet.")
    load_checkpoint()
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    include_gradcam: bool = Query(default=True),
) -> Dict[str, Any]:
    """Accept an uploaded Chest X-Ray image and return calibrated prediction + Grad-CAM."""
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid image file: {exc}") from exc

    try:
        return predict_xray_image(img, include_gradcam=include_gradcam)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
