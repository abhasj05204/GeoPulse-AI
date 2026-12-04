"""Probability calibration fitted exclusively on out-of-fold predictions."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted


def _logits(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Calibration probabilities must be finite values in [0, 1]")
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class SigmoidCalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Fit the base estimator on development rows; calibrate using purged OOF scores."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("Calibration requires binary 0/1 classes")
        return self

    def calibrate(self, labels, probabilities):
        check_is_fitted(self, "estimator_")
        if not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError("Calibration requires both target classes")
        self.calibrator_ = LogisticRegression(random_state=42).fit(_logits(probabilities), labels)
        return self

    def transform_probabilities(self, probabilities):
        check_is_fitted(self, "calibrator_")
        return self.calibrator_.predict_proba(_logits(probabilities))[:, 1]

    def predict_proba(self, X):
        check_is_fitted(self, "calibrator_")
        probabilities = self.estimator_.predict_proba(X)[:, 1]
        calibrated = self.transform_probabilities(probabilities)
        return np.column_stack([1 - calibrated, calibrated])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
