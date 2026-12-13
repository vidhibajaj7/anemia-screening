from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE) across probability bins.
    Measures how closely model confidence reflects true probability of anemia.
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = binids == i
        if np.any(mask):
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * np.abs(bin_acc - bin_conf)
    return float(ece)


def select_screening_threshold(
    y_val_true: np.ndarray, y_val_prob: np.ndarray, target_sensitivity: float = 0.85
) -> float:
    """
    Finds the highest probability threshold on the VALIDATION set that achieves
    at least `target_sensitivity` (minimizing critical missed anemia cases).
    """
    thresholds = np.linspace(0.05, 0.95, 181)
    best_thresh = 0.5
    best_spec = -1.0

    for t in thresholds:
        preds = (y_val_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val_true, preds, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        if sens >= target_sensitivity and spec > best_spec:
            best_spec = spec
            best_thresh = float(t)

    return best_thresh


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Computes comprehensive clinical screening metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)

    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    ece = compute_ece(y_true, y_prob)

    return {
        "threshold": float(threshold),
        "auroc": auroc,
        "pr_auc": pr_auc,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv_precision": float(ppv),
        "npv": float(npv),
        "ece": ece,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def compute_abstention_bands(
    y_prob: np.ndarray, low_thresh: float = 0.30, high_thresh: float = 0.70
) -> np.ndarray:
    """
    Maps probabilities into 3 distinct clinical screening zones:
    - 'low_risk' (prob < low_thresh)
    - 'uncertain_get_tested' (low_thresh <= prob < high_thresh)
    - 'likely_anemic' (prob >= high_thresh)
    """
    decisions = np.full(len(y_prob), "uncertain_get_tested", dtype=object)
    decisions[y_prob < low_thresh] = "low_risk"
    decisions[y_prob >= high_thresh] = "likely_anemic"
    return decisions
