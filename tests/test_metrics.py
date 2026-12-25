import json

import numpy as np
import pytest

from metrics import binary_metrics, bootstrap_ci, json_safe, pick_threshold


def test_binary_metrics_counts_oscc_as_positive():
    y_true = [0, 0, 0, 1, 1, 1, 1]
    y_prob = [0.1, 0.6, 0.2, 0.9, 0.8, 0.3, 0.7]
    result = binary_metrics(y_true, y_prob, threshold=0.5)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (2, 1, 1, 3)
    assert result["sensitivity"] == pytest.approx(3 / 4)
    assert result["specificity"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(5 / 7)
    assert result["balanced_accuracy"] == pytest.approx((3 / 4 + 2 / 3) / 2)


def test_binary_metrics_with_one_class_reports_nan_auc():
    result = binary_metrics([1, 1, 1], [0.9, 0.8, 0.4])
    assert np.isnan(result["roc_auc"]) and np.isnan(result["specificity"])
    assert json.dumps(json_safe(result))   # NaN must not reach the JSON file


def test_pick_threshold_meets_the_sensitivity_target():
    rng = np.random.default_rng(1)
    y_true = np.array([0] * 200 + [1] * 200)
    y_prob = np.concatenate([rng.beta(2, 5, 200), rng.beta(5, 2, 200)])
    threshold = pick_threshold(y_true, y_prob, min_sensitivity=0.95)
    achieved = binary_metrics(y_true, y_prob, threshold)["sensitivity"]
    assert achieved >= 0.95
    # one notch higher would break the target: the choice is the tightest one
    positives = np.sort(y_prob[y_true == 1])
    next_score = positives[positives > threshold][1]
    assert binary_metrics(y_true, y_prob, next_score)["sensitivity"] < 0.95


def test_pick_threshold_full_sensitivity_keeps_every_positive():
    y_true = [0, 0, 1, 1, 1]
    y_prob = [0.2, 0.5, 0.4, 0.7, 0.9]
    threshold = pick_threshold(y_true, y_prob, min_sensitivity=1.0)
    assert 0.2 < threshold < 0.4
    assert binary_metrics(y_true, y_prob, threshold)["sensitivity"] == 1.0


def test_pick_threshold_needs_positives():
    with pytest.raises(ValueError):
        pick_threshold([0, 0], [0.1, 0.2])


def test_bootstrap_interval_brackets_the_point_estimate_and_is_seeded():
    rng = np.random.default_rng(2)
    y_true = np.array([0] * 60 + [1] * 140)
    y_prob = np.clip(np.where(y_true == 1, 0.7, 0.3) + rng.normal(0, 0.2, 200), 0, 1)
    point = binary_metrics(y_true, y_prob)
    first = bootstrap_ci(y_true, y_prob, n_boot=300, seed=7)
    assert first == bootstrap_ci(y_true, y_prob, n_boot=300, seed=7)
    for name in ("accuracy", "sensitivity", "specificity", "roc_auc"):
        low, high = first[name]
        assert low <= point[name] <= high
        assert high - low < 0.3
