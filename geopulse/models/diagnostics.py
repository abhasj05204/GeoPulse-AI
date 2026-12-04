"""Bounded, JSON-compatible holdout evaluation curves."""
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


def _curve(x, y, x_name, y_name, limit=400):
    indices = np.unique(np.linspace(0, len(x) - 1, min(len(x), limit), dtype=int))
    return [{x_name: float(x[i]), y_name: float(y[i])} for i in indices]


def evaluation_diagnostics(labels, raw, calibrated, threshold):
    y = np.asarray(labels, dtype=int)
    raw = np.asarray(raw, dtype=float)
    calibrated = np.asarray(calibrated, dtype=float)
    curves = {}
    both_classes = len(np.unique(y)) == 2
    for name, probabilities in (("raw", raw), ("calibrated", calibrated)):
        observed, predicted = calibration_curve(y, probabilities, n_bins=10, strategy="quantile")
        reliability = _curve(predicted, observed, "mean_probability", "observed_rate")
        if both_classes:
            fpr, tpr, _ = roc_curve(y, probabilities)
            precision, recall, _ = precision_recall_curve(y, probabilities)
            roc = _curve(fpr, tpr, "false_positive_rate", "true_positive_rate")
            pr = _curve(recall, precision, "recall", "precision")
        else:
            roc, pr = [], []
        curves[name] = {"roc": roc, "precision_recall": pr, "calibration": reliability}
    matrix = confusion_matrix(y, calibrated >= threshold, labels=[0, 1])
    return {
        "scope": "untouched chronological holdout",
        "rows": len(y), "positive_rate": float(y.mean()),
        "decision_threshold": float(threshold),
        "confusion_matrix": matrix.tolist(),
        "class_order": [0, 1],
        "curves": curves,
        "curve_note": "ROC and precision-recall curves are downsampled for display; metrics use all rows.",
    }
