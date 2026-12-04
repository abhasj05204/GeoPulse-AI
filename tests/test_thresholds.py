import numpy as np
import pytest

from geopulse.models.thresholds import choose_thresholds


def test_threshold_separates_perfect_predictions():
    decision, bands = choose_thresholds([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert decision == pytest.approx(0.8)
    assert 0 <= bands["medium"] < bands["high"] <= 1


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_constant_probabilities_have_valid_bands(value):
    decision, bands = choose_thresholds([0, 1], [value, value])
    assert decision == value
    assert 0 <= bands["medium"] < bands["high"] <= 1


def test_invalid_probability_rejected():
    with pytest.raises(ValueError):
        choose_thresholds([0, 1], [np.nan, 0.5])
