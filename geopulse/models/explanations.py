"""Model-agnostic SHAP attributions for the calibrated recurrence probability."""
import numpy as np
import pandas as pd

from geopulse.features.panel import FEATURES


def explanation_background(train):
    # Reference rows come exclusively from the development period.
    return train[FEATURES].sample(n=min(16, len(train)), random_state=42).copy()


def explain_rows(model, background, rows):
    import shap

    frame = rows[FEATURES].astype(float)

    def probability(values):
        return model.predict_proba(pd.DataFrame(values, columns=FEATURES))[:, 1]

    explainer = shap.PermutationExplainer(
        probability, background[FEATURES], seed=42, feature_names=FEATURES
    )
    result = explainer(frame, max_evals=6 * len(FEATURES) + 1, silent=True)
    values = np.asarray(result.values, dtype=float)
    bases = np.asarray(result.base_values, dtype=float).reshape(-1)
    predictions = probability(frame.to_numpy())
    return values, bases, predictions


def global_explanation(model, background, test):
    sample = test[FEATURES].sample(n=min(24, len(test)), random_state=42)
    values, bases, predictions = explain_rows(model, background, sample)
    importance = sorted(
        [{"feature": feature, "mean_abs_shap": float(value)}
         for feature, value in zip(FEATURES, np.abs(values).mean(axis=0))],
        key=lambda row: row["mean_abs_shap"], reverse=True,
    )
    return {
        "method": "permutation_shap",
        "output_space": "calibrated_probability",
        "reference_rows": len(background),
        "sample_rows": len(sample),
        "sample_scope": "deterministic holdout sample",
        "max_additivity_error": float(np.max(np.abs(bases + values.sum(axis=1) - predictions))),
        "features": importance,
        "limitations": "Approximate attributions using a small development reference; correlated features are not causal effects.",
    }


def local_explanation(model, background, row):
    values, bases, predictions = explain_rows(model, background, row)
    contributions = [
        {"feature": feature, "value": float(row.iloc[0][feature]), "shap_value": float(value)}
        for feature, value in zip(FEATURES, values[0])
    ]
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return {
        "method": "permutation_shap",
        "output_space": "calibrated_probability",
        "base_probability": float(bases[0]),
        "predicted_probability": float(predictions[0]),
        "additivity_error": float(abs(bases[0] + values[0].sum() - predictions[0])),
        "contributions": contributions,
        "limitations": "Approximate model attribution, not causal evidence.",
    }
