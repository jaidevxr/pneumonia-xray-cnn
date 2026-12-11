"""Tests for FastAPI Chest X-Ray inference endpoints."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from src.pneumonia_cnn.data import prepare_deduplicated_splits

client = TestClient(app)


def test_health_and_model_info() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    assert "test_evaluation" in r_info.json()


def test_predict_image_upload() -> None:
    _, _, test_samples, _ = prepare_deduplicated_splits()
    with Image.open(test_samples[0].path) as img:
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

    r = client.post(
        "/predict?include_gradcam=false",
        files={"file": ("xray.jpg", buf, "image/jpeg")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in {"NORMAL", "PNEUMONIA"}
    assert 0.0 <= body["pneumonia_probability"] <= 1.0
