"""Invalid artifact contracts must fail before producing a risk estimate."""
import joblib
import numpy as np
import pytest

from geopulse.models.inference import RecurrencePredictor
from geopulse.models.thresholds import choose_thresholds
from geopulse.models.calibration import _logits


class FixedModel:
    classes_ = np.array([0, 1])

    def __init__(self, output):
        self.output = output

    def predict_proba(self, frame):
        return np.asarray(self.output)


@pytest.mark.parametrize("output", [[[0.2, 0.8]], [[-0.1, 1.1]], [[0.2, 0.2]],
                                     [[np.nan, 0.5]], [[0.5]], [[0.5, 0.5], [0.2, 0.8]]])
def test_probability_contract(tmp_path, output):
    path = tmp_path / "model.joblib"
    joblib.dump({"model": FixedModel(output), "model_name": "fixed",
                 "feature_columns": ["count_7d"]}, path)
    predictor = RecurrencePredictor(path)
    if output == [[0.2, 0.8]]:
        assert predictor.predict([{"count_7d": 1}])[0]["recurrence_probability"] == 0.8
    else:
        with pytest.raises(ValueError, match="probability output"):
            predictor.predict([{"count_7d": 1}])


@pytest.mark.parametrize("patch", [
    {"feature_columns": ["x", "x"]}, {"decision_threshold": 1.1},
    {"risk_thresholds": {"medium": .8, "high": .2}}, {"model_name": ""},
])
def test_bad_model_metadata_rejected(tmp_path, patch):
    path = tmp_path / "model.joblib"
    joblib.dump({"model": FixedModel([[.5, .5]]), "model_name": "fixed",
                 "feature_columns": ["x"], **patch}, path)
    with pytest.raises(ValueError):
        RecurrencePredictor(path)


@pytest.mark.parametrize("values", [[-0.1, .5], [.5, 1.1], [float("nan"), .5], [[.5]]])
def test_calibration_rejects_bad_probabilities(values):
    with pytest.raises(ValueError):
        _logits(values)


def test_threshold_labels_must_be_binary():
    with pytest.raises(ValueError):
        choose_thresholds([1, 2], [.1, .8])
