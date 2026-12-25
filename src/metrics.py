"""Binary metrics, threshold selection and bootstrap intervals. NumPy and scikit-learn only."""
import math

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

RATE_METRICS = ("accuracy", "balanced_accuracy", "sensitivity", "specificity",
                "precision", "f1", "roc_auc", "pr_auc")


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Metrics for label 1 = OSCC as the positive class."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": _ratio(tp + tn, len(y_true)),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": _ratio(tp, tp + fp),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both_classes else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def pick_threshold(y_true, y_prob, min_sensitivity: float = 0.95) -> float:
    """
    Highest threshold that still catches `min_sensitivity` of the OSCC cases.

    Sensitivity only falls as the threshold rises, so the highest threshold that
    meets the target is also the one with the best specificity under it. Call
    this on validation data only; the test split must never choose a threshold.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    positives = np.sort(y_prob[y_true == 1])
    if positives.size == 0:
        raise ValueError("no positive samples to pick a threshold from")
    must_catch = math.ceil(min_sensitivity * positives.size - 1e-9)
    lowest_kept = positives[positives.size - must_catch] if must_catch else positives[-1]
    below = y_prob[y_prob < lowest_kept]
    floor = float(below.max()) if below.size else 0.0
    # Midway between the last score that must count as OSCC and the next lower
    # score: same validation result, and no float rounding can flip it.
    return float((lowest_kept + floor) / 2)


def bootstrap_ci(y_true, y_prob, threshold: float = 0.5, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> dict:
    """
    Percentile bootstrap intervals for every rate metric.

    Resampling is stratified by class, so each resample keeps the split's class
    counts and both classes are always present.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y_true == label) for label in (0, 1)]
    samples = {name: [] for name in RATE_METRICS}
    for _ in range(n_boot):
        index = np.concatenate([rng.choice(rows, size=rows.size, replace=True) for rows in by_class])
        resampled = binary_metrics(y_true[index], y_prob[index], threshold)
        for name in RATE_METRICS:
            samples[name].append(resampled[name])
    return {
        name: [float(np.nanpercentile(values, 100 * alpha / 2)),
               float(np.nanpercentile(values, 100 * (1 - alpha / 2)))]
        for name, values in samples.items()
    }


def json_safe(value):
    """NaN is not valid JSON; write it as null."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
