import numpy as np
from anemia.evaluation.metrics import (
    compute_classification_metrics,
    select_screening_threshold,
    compute_abstention_bands,
)


def test_screening_metrics_and_abstention():
    """Generates synthetic predictions and validates ECE, thresholds, and clinical bands."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.35, 0.45, 0.55, 0.75, 0.85, 0.95])

    # Select threshold optimized for sensitivity >= 75%
    thresh = select_screening_threshold(y_true, y_prob, target_sensitivity=0.75)
    metrics = compute_classification_metrics(y_true, y_prob, threshold=thresh)

    assert metrics["sensitivity"] >= 0.75
    assert 0.0 <= metrics["auroc"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0

    # Test clinical decision boundaries
    bands = compute_abstention_bands(y_prob, low_thresh=0.30, high_thresh=0.70)
    assert bands[0] == "low_risk"
    assert bands[2] == "uncertain_get_tested"
    assert bands[-1] == "likely_anemic"
