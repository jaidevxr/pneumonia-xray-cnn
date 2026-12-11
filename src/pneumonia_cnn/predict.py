"""Lightweight inference service for Chest X-Ray Pneumonia screening with Grad-CAM."""

from __future__ import annotations

import base64
import io
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from PIL import Image
from torchvision import transforms

from .config import ARTIFACTS_DIR, CLASS_NAMES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from .gradcam import GradCAM, overlay_gradcam_on_image
from .models import build_cnn_model

torch.set_num_threads(1)


def _sigmoid_scalar(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@lru_cache(maxsize=2)
def load_checkpoint(
    ckpt_path: Path = ARTIFACTS_DIR / "best_pneumonia_cnn.pt",
) -> Tuple[torch.nn.Module, torch.nn.Module, Dict[str, Any]]:
    """Load and cache the trained CNN checkpoint."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. Run `python -m src.pneumonia_cnn.train` first."
        )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model, target_layer = build_cnn_model(arch=ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, target_layer, ckpt


def assign_risk_tier(probability: float, threshold: float) -> str:
    """Assign actionable clinical screening risk tier."""
    if probability < min(0.20, threshold * 0.6):
        return "Low Risk (Normal Likely)"
    if probability < threshold:
        return "Borderline / Clinical Correlation Advised"
    if probability < 0.80:
        return "Elevated Risk (Radiologist Review Recommended)"
    return "High Risk (Urgent Pneumonia Alert)"


def predict_xray_image(
    pil_img: Image.Image,
    include_gradcam: bool = True,
    ckpt_path: Path = ARTIFACTS_DIR / "best_pneumonia_cnn.pt",
) -> Dict[str, Any]:
    """Predict calibrated pneumonia probability and optional Grad-CAM overlay for one X-ray."""
    model, target_layer, ckpt = load_checkpoint(ckpt_path)
    image_size = int(ckpt.get("image_size", IMAGE_SIZE))
    temperature = float(ckpt["temperature"])
    threshold = float(ckpt["optimal_threshold"])

    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    # Downsample oversized uploads early to keep RAM usage low on 512MB containers
    rgb = pil_img.convert("RGB")
    if max(rgb.size) > 512:
        rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)

    inp = eval_tf(rgb).unsqueeze(0)

    overlay_b64 = None
    if include_gradcam:
        gradcam = GradCAM(model, target_layer)
        try:
            cam, logit = gradcam.generate(inp)
        finally:
            gradcam.remove_hooks()
        overlay_img = overlay_gradcam_on_image(rgb, cam)
        buf = io.BytesIO()
        overlay_img.save(buf, format="PNG")
        overlay_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    else:
        with torch.no_grad():
            logit = float(model(inp).item())

    prob = _sigmoid_scalar(logit / temperature)
    pred_label = int(prob >= threshold)

    return {
        "prediction": CLASS_NAMES[pred_label],
        "predicted_label": pred_label,
        "pneumonia_probability": round(prob, 4),
        "normal_probability": round(1.0 - prob, 4),
        "clinical_threshold": round(threshold, 4),
        "temperature": round(temperature, 4),
        "arch": ckpt["arch"],
        "risk_tier": assign_risk_tier(prob, threshold),
        "gradcam_overlay_png_base64": overlay_b64,
    }
