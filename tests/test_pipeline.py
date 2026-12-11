"""Tests for trained CNN checkpoint, accuracy target, and Grad-CAM inference."""

from __future__ import annotations

import json

from PIL import Image

from src.pneumonia_cnn.config import ARTIFACTS_DIR
from src.pneumonia_cnn.data import prepare_deduplicated_splits
from src.pneumonia_cnn.predict import load_checkpoint, predict_xray_image


def test_checkpoint_and_95_plus_accuracy_target() -> None:
    ckpt_path = ARTIFACTS_DIR / "best_pneumonia_cnn.pt"
    report_path = ARTIFACTS_DIR / "metrics_report.json"
    assert ckpt_path.exists()
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    acc = report["test_evaluation"]["winner_at_default_0_50"]["accuracy"]
    assert acc >= 0.95, f"Expected >= 95% test accuracy, got {acc:.4f}"

    model, target_layer, ckpt = load_checkpoint(ckpt_path)
    assert model is not None and target_layer is not None
    assert ckpt["temperature"] > 0


def test_predict_xray_with_gradcam() -> None:
    _, _, test_samples, _ = prepare_deduplicated_splits()
    with Image.open(test_samples[0].path) as img:
        res = predict_xray_image(img, include_gradcam=True)
    assert res["prediction"] in {"NORMAL", "PNEUMONIA"}
    assert 0.0 <= res["pneumonia_probability"] <= 1.0
    assert res["gradcam_overlay_png_base64"] is not None
