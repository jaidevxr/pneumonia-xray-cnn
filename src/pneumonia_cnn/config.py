"""Central configuration for the Chest X-Ray Pneumonia CNN pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "chest_xray"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

RANDOM_STATE = 42
IMAGE_SIZE = 160

# Clinical target encoding: Positive class (1) = PNEUMONIA, Negative class (0) = NORMAL
NORMAL_LABEL = 0
PNEUMONIA_LABEL = 1
CLASS_NAMES = {0: "NORMAL", 1: "PNEUMONIA"}

# ImageNet normalization statistics (used for pretrained medical backbones & consistent scaling)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Clinical screening target sensitivity
TARGET_MIN_SENSITIVITY = 0.95

# Verified HuggingFace dataset zip URLs (Kermany et al., Cell 2018 Chest X-Ray Pneumonia)
HF_ZIP_URLS = {
    "train": "https://huggingface.co/datasets/keremberke/chest-xray-classification/resolve/main/data/train.zip",
    "valid": "https://huggingface.co/datasets/keremberke/chest-xray-classification/resolve/main/data/valid.zip",
    "test": "https://huggingface.co/datasets/keremberke/chest-xray-classification/resolve/main/data/test.zip",
}
