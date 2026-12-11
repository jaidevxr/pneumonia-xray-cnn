"""FastAPI REST service for Chest X-Ray Pneumonia Detection & Grad-CAM."""

from __future__ import annotations

import io
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from src.pneumonia_cnn.config import ARTIFACTS_DIR
from src.pneumonia_cnn.predict import load_checkpoint, predict_xray_image

app = FastAPI(
    title="Chest X-Ray Pneumonia CNN API",
    description="Calibrated Deep Learning Pneumonia Screening & Grad-CAM Explainability API",
    version="1.0.0",
)


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> Dict[str, Any]:
    report_path = ARTIFACTS_DIR / "metrics_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=503, detail="Model not trained yet.")
    import json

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
