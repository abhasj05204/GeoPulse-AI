"""Holdout metrics and transparent historical-frequency baseline."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def probability_metrics(labels, probabilities):
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    both = len(np.unique(y)) == 2
    return {
        "pr_auc": float(average_precision_score(y, p)) if np.any(y == 1) else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def historical_frequency_probability(mean_daily_count, horizon_days: int):
    """Poisson event-rate baseline; assumes the prior 30-day rate is stationary."""
    if horizon_days < 1:
        raise ValueError("Prediction horizon must be positive")
    rate = np.asarray(mean_daily_count, dtype=float)
    if not np.isfinite(rate).all() or np.any(rate < 0):
        raise ValueError("Historical event rates must be finite and nonnegative")
    return -np.expm1(-rate * horizon_days)
