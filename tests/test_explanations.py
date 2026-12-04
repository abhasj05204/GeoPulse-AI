import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from geopulse.features.panel import FEATURES
from geopulse.models.explanations import explanation_background, global_explanation, local_explanation


def test_shap_attributions_explain_probability():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(40, len(FEATURES))), columns=FEATURES)
    y = (X.iloc[:, 0] > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    background = explanation_background(X)
    explanation = local_explanation(model, background, X.iloc[:1])
    assert len(explanation["contributions"]) == len(FEATURES)
    assert explanation["predicted_probability"] == pytest.approx(model.predict_proba(X.iloc[:1])[0, 1])
    assert explanation["additivity_error"] < 1e-6
    report = global_explanation(model, background, X.iloc[20:24])
    assert report["sample_rows"] == 4
    assert report["max_additivity_error"] < 1e-6
