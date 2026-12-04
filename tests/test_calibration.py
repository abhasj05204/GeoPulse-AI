import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from geopulse.models.calibration import SigmoidCalibratedClassifier


def test_sigmoid_calibration_roundtrip(tmp_path):
    X = np.arange(20).reshape(-1, 1)
    y = (X[:, 0] > 9).astype(int)
    model = SigmoidCalibratedClassifier(LogisticRegression()).fit(X, y)
    model.calibrate(y, np.linspace(0.1, 0.9, len(y)))
    p = model.predict_proba(X)
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1)
    assert np.all((p >= 0) & (p <= 1))
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    assert np.allclose(joblib.load(path).predict_proba(X), p)


def test_calibration_rejects_single_class():
    X = np.arange(10).reshape(-1, 1)
    model = SigmoidCalibratedClassifier(LogisticRegression()).fit(X, X[:, 0] % 2)
    with pytest.raises(ValueError, match="both"):
        model.calibrate([0, 0], [0.1, 0.2])
