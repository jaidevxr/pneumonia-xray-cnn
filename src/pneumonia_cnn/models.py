"""CNN architectures: Custom Residual-SE CNN (from scratch) + DenseNet-121 & ResNet-18."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models


class SqueezeExcite(nn.Module):
    """Channel attention block for medical radiograph feature recalibration."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class ResidualSEBlock(nn.Module):
    """Residual convolutional block with BatchNorm and Squeeze-and-Excitation."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SqueezeExcite(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + self.shortcut(x))
        return out


class CustomResidualSECNN(nn.Module):
    """From-scratch 4-stage Residual Squeeze-and-Excitation CNN for Chest X-Rays."""

    def __init__(self, dropout: float = 0.35) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ResidualSEBlock(16, 32, stride=2)
        self.stage2 = ResidualSEBlock(32, 64, stride=2)
        self.stage3 = ResidualSEBlock(64, 128, stride=2)
        self.stage4 = ResidualSEBlock(128, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        return self.head(x).squeeze(-1)


def build_cnn_model(arch: str, pretrained: bool = True) -> Tuple[nn.Module, nn.Module]:
    """Build a CNN model and return (model, gradcam_target_layer)."""
    if arch == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(in_features, 1),
        )
        # Wrap forward so output is 1D logits (B,)
        orig_forward = model.forward

        def _forward_flat(x: torch.Tensor) -> torch.Tensor:
            return orig_forward(x).squeeze(-1)

        model.forward = _forward_flat  # type: ignore[method-assign]
        target_layer = model.features.denseblock4
        return model, target_layer

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if pretrained:
            for name, param in model.named_parameters():
                if not (name.startswith("layer4") or name.startswith("fc")):
                    param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(in_features, 1),
        )
        orig_forward = model.forward

        def _forward_flat(x: torch.Tensor) -> torch.Tensor:
            return orig_forward(x).squeeze(-1)

        model.forward = _forward_flat  # type: ignore[method-assign]
        target_layer = model.layer4[-1]
        return model, target_layer

    if arch == "custom_se_cnn":
        model = CustomResidualSECNN(dropout=0.35)
        target_layer = model.stage4
        return model, target_layer

    raise ValueError(f"Unsupported architecture: {arch}")
