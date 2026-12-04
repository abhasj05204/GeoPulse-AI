import numpy as np
import pandas as pd

from geopulse.models.anomaly import ACTIVITY_FEATURES, fit_anomaly_detector, score_anomalies


def test_isolation_forest_flags_unusual_activity():
    rng = np.random.default_rng(42)
    train = pd.DataFrame(rng.normal(10, 0.3, (300, 6)), columns=ACTIVITY_FEATURES)
    detector = fit_anomaly_detector(train)
    rows = pd.DataFrame([[10] * 6, [1000] * 6], columns=ACTIVITY_FEATURES)
    normal, unusual = score_anomalies(detector, rows)
    assert unusual["anomaly_score"] > normal["anomaly_score"]
    assert unusual["is_anomaly"]
    assert not normal["is_anomaly"]
