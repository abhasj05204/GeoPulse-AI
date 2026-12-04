import numpy as np
import pandas as pd

from geopulse.features.panel import FEATURES
from geopulse.models.spatial_validation import spatial_block_validation


def panel():
    rows = []
    for date in pd.date_range("2025-01-01", periods=12):
        for cx in [0, 10, 20, 30, 40, 50]:
            target = int((date.day + cx // 10) % 2 == 0)
            rows.append({"created_date": date, "cx": cx, "cy": 0, "target": target,
                         **{name: float(target) for name in FEATURES}})
    return pd.DataFrame(rows)


def test_spatial_blocks_are_evaluated_on_future_dates():
    data = panel()
    train = data[data.created_date < "2025-01-09"]
    test = data[data.created_date >= "2025-01-09"]
    result = spatial_block_validation(train, test)
    assert result["status"] == "ok"
    assert len(result["folds"]) == 3
    assert sum(row["test_rows"] for row in result["folds"]) == len(test)
    assert all(row["train_cells"] == 4 and row["test_cells"] == 2 for row in result["folds"])
    assert np.isfinite(result["mean_pr_auc"])


def test_missing_or_insufficient_blocks_report_unavailable():
    data = panel()
    assert spatial_block_validation(data.drop(columns="cx"), data)["status"] == "unavailable"
    assert spatial_block_validation(data[data.cx == 0], data)["status"] == "unavailable"
