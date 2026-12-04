import json

import numpy as np
import pandas as pd

from geopulse.features.panel import FEATURES
from geopulse.models.optimize import optimize_random_forest


def test_random_forest_tuning_persists_purged_protocol(tmp_path):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.random((100, len(FEATURES))), columns=FEATURES)
    frame["created_date"] = pd.date_range("2025-01-01", periods=100)
    frame["target"] = np.arange(100) % 2
    result = optimize_random_forest(frame, 1, tmp_path, horizon_days=5)
    assert result["purged_rows"] == 5
    assert 0 <= result["best_cv_pr_auc"] <= 1
    assert result["best_params"]["random_state"] == 42
    assert json.loads((tmp_path / "rf_optimization.json").read_text()) == result
