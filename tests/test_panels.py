import pandas as pd
import pytest
from pyproj import Transformer

from geopulse.features.panel import build_panels


def sample_events():
    # Place points in adjacent 1 km cells using their projected coordinates.
    transformer = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform([585500, 586500, 585500], [4506500] * 3)
    return pd.DataFrame({
        "created_date": ["2025-01-01", "2025-01-02", "2025-01-10"],
        "latitude": lat, "longitude": lon,
    })


def test_snapshot_includes_last_day_without_inventing_labels():
    training, history, latest = build_panels(sample_events(), 1000, 3)
    assert history.created_date.max() == pd.Timestamp("2025-01-10")
    assert training.created_date.max() == pd.Timestamp("2025-01-07")
    assert latest.created_date.nunique() == 1
    assert latest.created_date.max() == pd.Timestamp("2025-01-11")
    assert "target" not in latest and "count" not in latest
    row = latest.loc[latest.cx == 585].iloc[0]
    assert row.count_7d == 1
    assert row.count_30d == 2
    assert row.days_since_last == 1
    assert row.neighbor_count_30d == 1
    assert history["count"].sum() == 3


def test_neighbor_features_exclude_same_day_and_self():
    _, history, _ = build_panels(sample_events(), 1000, 3)
    first = history.loc[(history.cx == 585) & (history.created_date == "2025-01-02")].iloc[0]
    later = history.loc[(history.cx == 585) & (history.created_date == "2025-01-03")].iloc[0]
    assert first.count_30d == 1 and first.neighbor_count_30d == 0
    assert later.count_30d == 1 and later.neighbor_count_30d == 1


def test_explicit_observation_window_preserves_zero_event_days():
    _, history, latest = build_panels(
        sample_events(), 1000, 3, observation_start="2024-12-30", observation_end="2025-01-12"
    )
    assert history.created_date.min() == pd.Timestamp("2024-12-30")
    assert history.created_date.max() == pd.Timestamp("2025-01-12")
    assert latest.created_date.max() == pd.Timestamp("2025-01-13")
    assert history["count"].sum() == 3


def test_reject_observation_window_that_truncates_input():
    with pytest.raises(ValueError, match="contain"):
        build_panels(sample_events(), 1000, 3, observation_end="2025-01-09")


def test_training_population_does_not_use_future_cell_discovery():
    training, history, latest = build_panels(sample_events(), 1000, 3)
    assert training.loc[training.cx == 585, "created_date"].min() == pd.Timestamp("2025-01-02")
    assert training.loc[training.cx == 586, "created_date"].min() == pd.Timestamp("2025-01-03")
    assert len(history) == 20
    assert len(latest) == 2


def test_labelling_rejects_gaps_and_orders_shuffled_history():
    from geopulse.features.panel import label_panel

    expected, history, _ = build_panels(sample_events(), 1000, 3)
    pd.testing.assert_frame_equal(expected, label_panel(history.sample(frac=1, random_state=4), 3))
    with pytest.raises(ValueError, match="consecutive"):
        label_panel(history.drop(index=2), 3)
    with pytest.raises(ValueError, match="duplicate"):
        label_panel(pd.concat([history, history.iloc[[0]]]), 3)
