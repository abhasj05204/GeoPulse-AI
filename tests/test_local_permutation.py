import numpy as np
import pandas as pd

from geopulse.features.panel import FEATURES
from geopulse.models.explanations import local_explanation, local_permutation_values


class AdditiveProbability:
    def predict_proba(self, frame):
        probability = .2 + frame.to_numpy().sum(axis=1) * .01
        return np.column_stack((1 - probability, probability))


def test_local_permutation_matches_additive_shapley_oracle():
    model = AdditiveProbability()
    background = pd.DataFrame([np.zeros(len(FEATURES)), np.ones(len(FEATURES))], columns=FEATURES)
    row = pd.DataFrame([np.arange(len(FEATURES)) / 10], columns=FEATURES)
    values, base, prediction = local_permutation_values(model, background, row)
    np.testing.assert_allclose(values, .01 * (row.iloc[0].to_numpy() - .5), atol=1e-12)
    assert abs(base + values.sum() - prediction) < 1e-12
    assert local_explanation(model, background, row) == local_explanation(model, background, row)


def test_local_permutation_explains_interactions_additively():
    class InteractionProbability:
        def predict_proba(self, frame):
            p = .2 + frame.iloc[:, 0].to_numpy() * frame.iloc[:, 1].to_numpy() * .1
            return np.column_stack((1 - p, p))

    reference = pd.DataFrame(np.zeros((2, len(FEATURES))), columns=FEATURES)
    row = pd.DataFrame(np.ones((1, len(FEATURES))), columns=FEATURES)
    report = local_explanation(InteractionProbability(), reference, row)
    actual = {item["feature"]: item["shap_value"] for item in report["contributions"]}
    assert np.isclose(actual[FEATURES[0]], .05)
    assert np.isclose(actual[FEATURES[1]], .05)
    assert report["additivity_error"] < 1e-12
    assert report["permutation_paths"] == 6
