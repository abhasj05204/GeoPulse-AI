import pytest

from backend.services.models import validate_features


@pytest.mark.parametrize("features", [
    {"count_7d": -1},
    {"month": 13},
    {"day_of_week": 2.5},
    {"count_7d": 3, "count_30d": 2, "count_90d": 1},
])
def test_impossible_feature_values_are_rejected(features):
    with pytest.raises(ValueError):
        validate_features(features, list(features))


def test_feature_contract_rejects_missing_and_extra():
    with pytest.raises(ValueError, match="Missing"):
        validate_features({"count_7d": 1}, ["count_7d", "count_30d"])
    with pytest.raises(ValueError, match="Unexpected"):
        validate_features({"count_7d": 1, "other": 2}, ["count_7d"])
    validate_features({"count_7d": 1}, ["count_7d"])
