"""Unsupervised unusual activity scoring; not a recurrence probability."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ACTIVITY_FEATURES = [
    "count_7d", "count_30d", "count_90d", "mean_daily_30d",
    "days_since_last", "neighbor_count_30d",
]


def fit_anomaly_detector(train, *, quantile=0.95):
    if not 0 < quantile < 1:
        raise ValueError("Anomaly quantile must lie between zero and one")
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        IsolationForest(n_estimators=150, max_samples=256, random_state=42, n_jobs=2),
    )
    X = train[ACTIVITY_FEATURES]
    model.fit(X)
    scores = -model.score_samples(X)
    return {
        "model": model, "features": ACTIVITY_FEATURES,
        "threshold": float(np.quantile(scores, quantile)),
        "reference_quantile": quantile,
    }


def score_anomalies(artifact, frame):
    scores = -artifact["model"].score_samples(frame[artifact["features"]])
    return [
        {"anomaly_score": float(score), "is_anomaly": bool(score > artifact["threshold"])}
        for score in scores
    ]


def anomaly_summary(artifact, frame):
    results = score_anomalies(artifact, frame)
    return {
        "method": "isolation_forest",
        "threshold": artifact["threshold"],
        "reference_quantile": artifact["reference_quantile"],
        "features": artifact["features"],
        "holdout_rows": len(results),
        "holdout_flagged": sum(row["is_anomaly"] for row in results),
        "interpretation": "Unusual activity relative to development observations; not verified incidents or severity.",
    }
