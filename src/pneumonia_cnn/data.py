"""Real Chest X-Ray dataset downloader, MD5 deduplication, and PyTorch DataLoaders."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import (
    DATA_DIR,
    HF_ZIP_URLS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NORMAL_LABEL,
    PNEUMONIA_LABEL,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class ImageSample:
    """Single chest X-ray sample metadata."""

    path: Path
    label: int
    md5: str


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_extract_dataset(data_dir: Path = DATA_DIR) -> Dict[str, Path]:
    """Download and extract real Kermany Chest X-Ray splits if not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    split_dirs: Dict[str, Path] = {}

    for split_name, url in HF_ZIP_URLS.items():
        split_dir = data_dir / split_name
        split_dirs[split_name] = split_dir
        existing_imgs = list(split_dir.rglob("*.jp*g")) + list(split_dir.rglob("*.png")) if split_dir.exists() else []
        if len(existing_imgs) > 0:
            continue

        zip_path = data_dir / f"{split_name}.zip"
        if not zip_path.exists():
            print(f"Downloading {split_name}.zip from HuggingFace...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)

        print(f"Extracting {split_name}.zip...")
        split_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(split_dir)

    return split_dirs


def _infer_label_from_path(path: Path) -> int:
    parts_upper = [p.upper() for p in path.parts]
    if "PNEUMONIA" in parts_upper:
        return PNEUMONIA_LABEL
    if "NORMAL" in parts_upper:
        return NORMAL_LABEL
    raise ValueError(f"Cannot infer label (NORMAL/PNEUMONIA) from path: {path}")


def scan_split_samples(split_dir: Path) -> List[ImageSample]:
    """Scan a split directory for valid images and compute MD5 hashes."""
    samples: List[ImageSample] = []
    for p in sorted(split_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS:
            label = _infer_label_from_path(p)
            samples.append(ImageSample(path=p, label=label, md5=_md5_file(p)))
    return samples


def prepare_deduplicated_splits(
    data_dir: Path = DATA_DIR,
) -> Tuple[List[ImageSample], List[ImageSample], List[ImageSample], Dict[str, object]]:
    """Load train/valid/test splits and enforce zero MD5 duplicate leakage across splits."""
    split_dirs = download_and_extract_dataset(data_dir)
    raw_test = scan_split_samples(split_dirs["test"])
    raw_valid = scan_split_samples(split_dirs["valid"])
    raw_train = scan_split_samples(split_dirs["train"])

    # Priority: keep untouched test hashes first, then valid, then train
    test_hashes = set()
    test_samples: List[ImageSample] = []
    for s in raw_test:
        if s.md5 not in test_hashes:
            test_hashes.add(s.md5)
            test_samples.append(s)

    valid_hashes = set()
    valid_samples: List[ImageSample] = []
    removed_valid_leaks = 0
    for s in raw_valid:
        if s.md5 in test_hashes:
            removed_valid_leaks += 1
            continue
        if s.md5 not in valid_hashes:
            valid_hashes.add(s.md5)
            valid_samples.append(s)

    train_hashes = set()
    train_samples: List[ImageSample] = []
    removed_train_leaks = 0
    for s in raw_train:
        if s.md5 in test_hashes or s.md5 in valid_hashes:
            removed_train_leaks += 1
            continue
        if s.md5 not in train_hashes:
            train_hashes.add(s.md5)
            train_samples.append(s)

    def _stats(items: List[ImageSample]) -> Dict[str, int]:
        n_pos = sum(1 for x in items if x.label == PNEUMONIA_LABEL)
        return {"total": len(items), "pneumonia": n_pos, "normal": len(items) - n_pos}

    audit = {
        "raw_counts": {"train": len(raw_train), "valid": len(raw_valid), "test": len(raw_test)},
        "removed_cross_split_or_intra_duplicates": {
            "train": len(raw_train) - len(train_samples),
            "valid": len(raw_valid) - len(valid_samples),
            "test": len(raw_test) - len(test_samples),
            "train_leaks_into_val_or_test": removed_train_leaks,
            "valid_leaks_into_test": removed_valid_leaks,
        },
        "clean_splits": {
            "train": _stats(train_samples),
            "valid": _stats(valid_samples),
            "test": _stats(test_samples),
        },
    }
    return train_samples, valid_samples, test_samples, audit


def get_transforms(image_size: int = IMAGE_SIZE) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return clinically valid train augmentations and deterministic eval transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=7),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class ChestXRayDataset(Dataset):
    """PyTorch Dataset for Chest X-Ray radiographs with in-RAM resized image cache."""

    def __init__(self, samples: List[ImageSample], transform: transforms.Compose, cache_size: int = IMAGE_SIZE) -> None:
        self.samples = samples
        self.transform = transform
        self._cache: List[Image.Image] = []
        for s in samples:
            with Image.open(s.path) as img:
                self._cache.append(img.convert("RGB").resize((cache_size, cache_size), Image.Resampling.BILINEAR))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        tensor = self.transform(self._cache[idx])
        label = torch.tensor(float(sample.label), dtype=torch.float32)
        return tensor, label


def build_dataloaders(
    train_samples: List[ImageSample],
    valid_samples: List[ImageSample],
    test_samples: List[ImageSample],
    batch_size: int = 32,
    image_size: int = IMAGE_SIZE,
) -> Tuple[DataLoader, DataLoader, DataLoader, float]:
    """Build DataLoaders and compute exact training positive class weight."""
    train_tf, eval_tf = get_transforms(image_size=image_size)
    train_ds = ChestXRayDataset(train_samples, train_tf)
    valid_ds = ChestXRayDataset(valid_samples, eval_tf)
    test_ds = ChestXRayDataset(test_samples, eval_tf)

    n_pos = sum(1 for s in train_samples if s.label == PNEUMONIA_LABEL)
    n_neg = len(train_samples) - n_pos
    pos_weight = float(n_neg / max(n_pos, 1))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, valid_loader, test_loader, pos_weight
