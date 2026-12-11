"""True Grad-CAM visual explainability for Chest X-Ray CNNs."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Gradient-weighted Class Activation Mapping on a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        self._activations = out.detach()

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_in: Tuple[torch.Tensor | None, ...],
        grad_out: Tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_out[0] is not None:
            self._gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()

    def generate(self, input_tensor: torch.Tensor) -> Tuple[np.ndarray, float]:
        """Compute normalized [0, 1] Grad-CAM heatmap and raw logit for a (1, C, H, W) tensor."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logit = self.model(input_tensor)
        score = logit.sum()
        score.backward()

        assert self._activations is not None and self._gradients is not None
        # Global average pooling of gradients over spatial dimensions
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, float(logit.detach().item())


def overlay_gradcam_on_image(
    pil_img: Image.Image,
    cam_heatmap: np.ndarray,
    alpha: float = 0.42,
) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap onto the original chest X-ray image."""
    base = pil_img.convert("RGB").resize((cam_heatmap.shape[1], cam_heatmap.shape[0]))
    base_np = np.asarray(base, dtype=np.float32) / 255.0
    jet = matplotlib.colormaps["jet"](cam_heatmap)[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * base_np + alpha * jet
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def save_gradcam_gallery(
    cases: List[Tuple[Image.Image, np.ndarray, str]],
    out_path: Path,
) -> str:
    """Save a side-by-side Grad-CAM gallery of test X-ray predictions."""
    n = len(cases)
    fig, axes = plt.subplots(n, 2, figsize=(8, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (orig_img, cam, title) in enumerate(cases):
        overlay = overlay_gradcam_on_image(orig_img, cam)
        axes[row_idx, 0].imshow(orig_img.convert("RGB").resize((224, 224)))
        axes[row_idx, 0].set_title(f"Original: {title}", fontsize=9.5)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(overlay)
        axes[row_idx, 1].set_title("Grad-CAM Lung Attention", fontsize=9.5)
        axes[row_idx, 1].axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)
