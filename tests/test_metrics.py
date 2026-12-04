import numpy as np
import pytest

from geopulse.models.metrics import historical_frequency_probability, probability_metrics


def test_historical_baseline_is_monotone_and_bounded():
    p = historical_frequency_probability([0, 0.1, 1], 30)
    assert p[0] == 0
    assert np.all(np.diff(p) > 0)
    assert np.all(p <= 1)
    assert p[1] == pytest.approx(1 - np.exp(-3))


def test_single_class_metrics_explicitly_mark_roc_undefined():
    result = probability_metrics([0, 0], [0.1, 0.2])
    assert result["roc_auc"] is None
    assert result["pr_auc"] is None
    assert result["brier_score"] == pytest.approx(0.025)
