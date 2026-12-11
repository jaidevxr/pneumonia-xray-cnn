"""End-to-end training, calibration, statistical testing, Grad-CAM, and export."""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from .config import ARTIFACTS_DIR, DATA_DIR, IMAGE_SIZE, PLOTS_DIR, RANDOM_STATE
from .data import build_dataloaders, get_transforms, prepare_deduplicated_splits
from .evaluate import (
    compute_metrics,
    fit_temperature_scaling,
    mcnemar_exact_test,
    optimize_threshold_on_val,
    save_all_diagnostic_plots,
    sigmoid,
)
from .gradcam import GradCAM, save_gradcam_gallery
from .models import build_cnn_model


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference and return (logits, labels)."""
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device)
        logits = model(x).cpu().numpy()
        all_logits.append(logits)
        all_labels.append(y.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels).astype(int)


def train_one_model(
    arch: str,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    pos_weight: float,
    device: torch.device,
    epochs: int = 8,
    lr: float = 2e-4,
    patience: int = 3,
) -> Tuple[nn.Module, nn.Module, List[Dict[str, float]], Dict[str, Any]]:
    """Train a CNN with AdamW, CosineAnnealingLR, weighted BCE, and early stopping."""
    pretrained = arch != "custom_se_cnn"
    model, target_layer = build_cnn_model(arch=arch, pretrained=pretrained)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_auc = -1.0
    best_state: Dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_items = 0
        train_correct = 0

        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * len(y)
            n_items += len(y)
            train_correct += int(((torch.sigmoid(logits) >= 0.5).float() == y).sum().item())
            if batch_idx % 20 == 0 or batch_idx == len(train_loader):
                print(f"      [{arch}] Epoch {epoch:02d} batch {batch_idx}/{len(train_loader)} loss={loss.item():.4f}")

        scheduler.step()
        train_loss = running_loss / max(n_items, 1)
        train_acc = train_correct / max(n_items, 1)

        val_logits, val_labels = predict_logits(model, valid_loader, device)
        val_probs = sigmoid(val_logits)
        val_loss = float(
            nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))(
                torch.tensor(val_logits, dtype=torch.float32),
                torch.tensor(val_labels, dtype=torch.float32),
            ).item()
        )
        val_auc = float(roc_auc_score(val_labels, val_probs))
        val_acc = float(accuracy_score(val_labels, (val_probs >= 0.5).astype(int)))
        elapsed = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_auc": round(val_auc, 4),
                "val_acc": round(val_acc, 4),
                "seconds": round(elapsed, 1),
            }
        )
        print(
            f"    [{arch}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_auc={val_auc:.4f} | val_acc={val_acc:.4f} ({elapsed:.1f}s)"
        )

        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"    [{arch}] Early stopping at epoch {epoch} (best val_auc={best_val_auc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, target_layer, history, {"best_val_auc": round(best_val_auc, 4)}


def run_training_pipeline(
    epochs_transfer: int = 8,
    epochs_custom: int = 10,
    batch_size: int = 32,
    artifacts_dir: Path = ARTIFACTS_DIR,
    plots_dir: Path = PLOTS_DIR,
    data_dir: Path = DATA_DIR,
) -> Dict[str, Any]:
    """Execute full Chest X-Ray CNN pipeline and save verified artifacts."""
    set_seed(RANDOM_STATE)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[1/6] Preparing real Kermany Chest X-Ray dataset (device={device})...")
    train_samples, valid_samples, test_samples, audit = prepare_deduplicated_splits(data_dir=data_dir)
    print(f"      Clean splits: {audit['clean_splits']}")
    print(f"      Deduplication audit: {audit['removed_cross_split_or_intra_duplicates']}")

    train_loader, valid_loader, test_loader, pos_weight = build_dataloaders(
        train_samples,
        valid_samples,
        test_samples,
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
    )

    print("[2/6] Training & comparing CNN architectures...")
    histories: Dict[str, List[Dict[str, float]]] = {}
    trained_models: Dict[str, Dict[str, Any]] = {}

    for arch, ep, lr in [
        ("custom_se_cnn", epochs_custom, 6e-4),
        ("resnet18", epochs_transfer, 2e-4),
    ]:
        model, target_layer, hist, summary = train_one_model(
            arch=arch,
            train_loader=train_loader,
            valid_loader=valid_loader,
            pos_weight=pos_weight,
            device=device,
            epochs=ep,
            lr=lr,
        )
        histories[arch] = hist
        val_logits, val_labels = predict_logits(model, valid_loader, device)
        test_logits, test_labels = predict_logits(model, test_loader, device)
        trained_models[arch] = {
            "model": model,
            "target_layer": target_layer,
            "summary": summary,
            "val_logits": val_logits,
            "val_labels": val_labels,
            "test_logits": test_logits,
            "test_labels": test_labels,
        }

    # Select winner by validation ROC-AUC
    winner_arch = max(
        trained_models.keys(),
        key=lambda k: trained_models[k]["summary"]["best_val_auc"],
    )
    other_arch = [k for k in trained_models if k != winner_arch][0]
    winner = trained_models[winner_arch]
    print(f"[3/6] Winning CNN: {winner_arch} (val_auc={winner['summary']['best_val_auc']:.4f})")

    print("[4/6] Fitting Temperature Scaling & optimizing clinical threshold on validation set...")
    temperature = fit_temperature_scaling(winner["val_logits"], winner["val_labels"])
    val_cal_prob = sigmoid(winner["val_logits"] / temperature)
    th_info = optimize_threshold_on_val(winner["val_labels"], val_cal_prob)
    opt_th = float(th_info["optimal_threshold"])
    print(f"      Temperature T={temperature:.4f} | Clinical threshold={opt_th:.4f}")

    print("[5/6] Evaluating on untouched test set + McNemar's test + diagnostic plots...")
    raw_test_prob = sigmoid(winner["test_logits"])
    cal_test_prob = sigmoid(winner["test_logits"] / temperature)
    y_test = winner["test_labels"]

    test_metrics_default = compute_metrics(y_test, cal_test_prob, threshold=0.50)
    test_metrics_clinical = compute_metrics(y_test, cal_test_prob, threshold=opt_th)

    other_test_prob = sigmoid(trained_models[other_arch]["test_logits"])
    other_metrics = compute_metrics(y_test, other_test_prob, threshold=0.50)

    mcnemar = mcnemar_exact_test(
        y_true=y_test,
        pred_a=(cal_test_prob >= 0.50).astype(int),
        pred_b=(other_test_prob >= 0.50).astype(int),
    )

    plot_paths = save_all_diagnostic_plots(
        history_map=histories,
        y_test=y_test,
        raw_test_prob=raw_test_prob,
        cal_test_prob=cal_test_prob,
        optimal_threshold=opt_th,
        plots_dir=plots_dir,
    )

    print("[6/6] Generating Grad-CAM gallery & saving checkpoint...")
    _, eval_tf = get_transforms(IMAGE_SIZE)
    gradcam = GradCAM(winner["model"], winner["target_layer"])
    gallery_cases = []
    # Pick 2 Pneumonia and 2 Normal cases from test set
    pos_indices = [i for i, s in enumerate(test_samples) if s.label == 1][:2]
    neg_indices = [i for i, s in enumerate(test_samples) if s.label == 0][:2]
    for idx in pos_indices + neg_indices:
        s = test_samples[idx]
        with Image.open(s.path) as img:
            orig = img.convert("RGB")
        inp = eval_tf(orig).unsqueeze(0).to(device)
        cam, _ = gradcam.generate(inp)
        prob_i = float(cal_test_prob[idx])
        gt = "PNEUMONIA" if s.label == 1 else "NORMAL"
        gallery_cases.append((orig, cam, f"True={gt}, P(Pneumonia)={prob_i:.2%}"))
    gradcam.remove_hooks()

    ckpt_path = artifacts_dir / "best_pneumonia_cnn.pt"
    torch.save(
        {
            "arch": winner_arch,
            "state_dict": winner["model"].state_dict(),
            "temperature": temperature,
            "optimal_threshold": opt_th,
            "image_size": IMAGE_SIZE,
        },
        ckpt_path,
    )

    gradcam_path = save_gradcam_gallery(gallery_cases, plots_dir / "gradcam_gallery.png")
    plot_paths["gradcam_gallery"] = gradcam_path

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "Kermany et al. (Cell 2018) Chest X-Ray Pneumonia",
            "audit": audit,
            "train_pos_weight": round(pos_weight, 4),
        },
        "training_histories": histories,
        "selected_model": {
            "arch": winner_arch,
            "temperature": round(temperature, 4),
            "threshold_optimization": th_info,
        },
        "test_evaluation": {
            "winner_at_default_0_50": test_metrics_default,
            "winner_at_clinical_threshold": test_metrics_clinical,
            "baseline_model": {"arch": other_arch, "at_0_50": other_metrics},
            "mcnemar_test_winner_vs_baseline": mcnemar,
        },
        "plots": plot_paths,
    }
    report_path = artifacts_dir / "metrics_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Done! Test Accuracy={test_metrics_default['accuracy']:.2%} "
        f"(ROC-AUC={test_metrics_default['roc_auc']:.4f}, "
        f"Clinical Sensitivity={test_metrics_clinical['sensitivity_recall']:.2%})"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-transfer", type=int, default=8)
    parser.add_argument("--epochs-custom", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run_training_pipeline(
        epochs_transfer=args.epochs_transfer,
        epochs_custom=args.epochs_custom,
        batch_size=args.batch_size,
    )
