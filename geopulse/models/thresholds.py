"""Select operating thresholds using development-only predictions."""
import numpy as np
from sklearn.metrics import precision_recall_curve


def choose_thresholds(labels, probabilities) -> tuple[float, dict]:
    labels = np.asarray(labels)
    p = np.asarray(probabilities, dtype=float)
    if (labels.ndim != 1 or p.ndim != 1 or len(labels) != len(p)
            or not np.array_equal(np.unique(labels), [0, 1])):
        raise ValueError("Threshold selection requires aligned binary labels")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and between zero and one")
    precision, recall, thresholds = precision_recall_curve(labels, p)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    # Highest threshold among tied F1 values favors fewer false alarms.
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
    decision = float(thresholds[best])
    medium, high = map(float, np.quantile(p, [0.5, 0.8]))
    if high <= medium:
        if high == 1.0:
            medium = float(np.nextafter(high, 0.0))
        else:
            high = float(np.nextafter(medium, 1.0))
    return decision, {
        "medium": medium, "high": high,
        "method": "50th/80th percentile of calibrated purged temporal out-of-fold probabilities",
    }
