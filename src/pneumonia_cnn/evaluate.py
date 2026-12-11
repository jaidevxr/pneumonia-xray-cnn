"""Statistical evaluation, Temperature Scaling calibration, McNemar's test, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import RANDOM_STATE, TARGET_MIN_SENSITIVITY


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 on validation logits to minimize NLL."""
    y = val_labels.astype(float)

    def nll_loss(temp: float) -> float:
        p = np.clip(sigmoid(val_logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll_loss, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Any,
    n_bootstrap: int = 1000,
    random_state: int = RANDOM_STATE,
) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval."""
    rng = np.random.default_rng(random_state)
    vals: List[float] = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(float(metric_fn(y_true[idx], y_score[idx])))
    low, high = np.percentile(vals, [2.5, 97.5])
    return float(low), float(high)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute full clinical classification, calibration, and 95% CI metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    acc = float(accuracy_score(y_true, y_pred))
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))

    acc_ci = bootstrap_ci(y_true, y_pred, accuracy_score)
    roc_ci = bootstrap_ci(y_true, y_prob, roc_auc_score)
    pr_ci = bootstrap_ci(y_true, y_prob, average_precision_score)

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(acc, 4),
        "accuracy_ci95": [round(acc_ci[0], 4), round(acc_ci[1], 4)],
        "roc_auc": round(roc, 4),
        "roc_auc_ci95": [round(roc_ci[0], 4), round(roc_ci[1], 4)],
        "pr_auc": round(pr, 4),
        "pr_auc_ci95": [round(pr_ci[0], 4), round(pr_ci[1], 4)],
        "sensitivity_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "precision_ppv": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "npv": round(float(npv), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2_score": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(expected_calibration_error(y_true, y_prob), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def optimize_threshold_on_val(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    min_sensitivity: float = TARGET_MIN_SENSITIVITY,
) -> Dict[str, Any]:
    """Select threshold on validation set achieving >= min_sensitivity and max accuracy/F2."""
    best_valid = None
    best_fallback = None
    for th in np.linspace(0.10, 0.90, 161):
        y_pred = (val_prob >= th).astype(int)
        sens = recall_score(y_val, y_pred, zero_division=0)
        acc = accuracy_score(y_val, y_pred)
        f2 = fbeta_score(y_val, y_pred, beta=2.0, zero_division=0)
        cand = {"threshold": float(th), "sensitivity": float(sens), "accuracy": float(acc), "f2": float(f2)}
        if best_fallback is None or acc > best_fallback["accuracy"]:
            best_fallback = cand
        if sens >= min_sensitivity:
            if best_valid is None or (acc, f2) > (best_valid["accuracy"], best_valid["f2"]):
                best_valid = cand

    chosen = best_valid if best_valid is not None else best_fallback
    assert chosen is not None
    return {
        "optimal_threshold": round(chosen["threshold"], 4),
        "val_sensitivity": round(chosen["sensitivity"], 4),
        "val_accuracy": round(chosen["accuracy"], 4),
        "val_f2": round(chosen["f2"], 4),
    }


def mcnemar_exact_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> Dict[str, Any]:
    """Exact McNemar's test comparing two classifiers on the same test set."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n10 = int(np.sum(correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))
    n_disc = n10 + n01
    p_val = float(binomtest(min(n10, n01), n=max(n_disc, 1), p=0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "model_a_only_correct": n10,
        "model_b_only_correct": n01,
        "discordant_pairs": n_disc,
        "p_value": round(p_val, 6),
        "statistically_significant_alpha_0_05": bool(p_val < 0.05),
    }


def save_all_diagnostic_plots(
    history_map: Dict[str, List[Dict[str, float]]],
    y_test: np.ndarray,
    raw_test_prob: np.ndarray,
    cal_test_prob: np.ndarray,
    optimal_threshold: float,
    plots_dir: Path,
) -> Dict[str, str]:
    """Save training curves, ROC/PR curves, calibration diagram, and confusion matrices."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    paths: Dict[str, str] = {}

    # 1. Training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, hist in history_map.items():
        epochs = [h["epoch"] for h in hist]
        axes[0].plot(epochs, [h["val_loss"] for h in hist], marker="o", label=f"{name} Val Loss")
        axes[1].plot(epochs, [h["val_acc"] for h in hist], marker="o", label=f"{name} Val Acc")
    axes[0].set_title("Validation Loss by Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted BCE Loss")
    axes[0].legend()
    axes[1].set_title("Validation Accuracy by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    p1 = plots_dir / "training_curves.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    paths["training_curves"] = str(p1)

    # 2. ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fpr, tpr, ths = roc_curve(y_test, cal_test_prob)
    roc_auc = roc_auc_score(y_test, cal_test_prob)
    axes[0].plot(fpr, tpr, color="#1d4ed8", lw=2.2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8")
    idx = int(np.argmin(np.abs(ths - optimal_threshold)))
    axes[0].scatter(fpr[idx], tpr[idx], color="#dc2626", s=70, zorder=5, label=f"Threshold ({optimal_threshold:.2f})")
    axes[0].set_title("Untouched Test ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].legend(loc="lower right")

    prec, rec, _ = precision_recall_curve(y_test, cal_test_prob)
    pr_auc = average_precision_score(y_test, cal_test_prob)
    axes[1].plot(rec, prec, color="#059669", lw=2.2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title("Untouched Test Precision-Recall Curve")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].legend(loc="lower left")
    p2 = plots_dir / "roc_pr_curves.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    paths["roc_pr_curves"] = str(p2)

    # 3. Calibration Curve
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    pt_raw, pp_raw = calibration_curve(y_test, raw_test_prob, n_bins=8)
    pt_cal, pp_cal = calibration_curve(y_test, cal_test_prob, n_bins=8)
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect Calibration")
    ax.plot(pp_raw, pt_raw, "o-", color="#f59e0b", label="Uncalibrated CNN")
    ax.plot(pp_cal, pt_cal, "s-", color="#2563eb", label="Temperature-Scaled CNN")
    ax.set_title("Reliability Diagram (Probability Calibration)")
    ax.set_xlabel("Mean Predicted Probability (Pneumonia)")
    ax.set_ylabel("Observed Fraction of Pneumonia")
    ax.legend()
    p3 = plots_dir / "calibration_curve.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    paths["calibration_curve"] = str(p3)

    # 4. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, th, title in [
        (axes[0], 0.50, "Default Threshold (0.50)"),
        (axes[1], optimal_threshold, f"Clinical Threshold ({optimal_threshold:.2f})"),
    ]:
        cm = confusion_matrix(y_test, (cal_test_prob >= th).astype(int))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["NORMAL (0)", "PNEUMONIA (1)"],
            yticklabels=["NORMAL (0)", "PNEUMONIA (1)"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
    p4 = plots_dir / "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    paths["confusion_matrix"] = str(p4)

    return paths
