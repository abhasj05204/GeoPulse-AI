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


def local_permutation_values(model, background, row):
    """Approximate interventional Shapley values with six deterministic paths.

    Average marginal probability changes over paired forward/reverse permutations
    and the saved development background. No SHAP/Numba import at serving time.
    """
    if len(row) != 1 or background.empty:
        raise ValueError("Local explanation requires one row and a reference background")
    reference = background[FEATURES].to_numpy(dtype=float)
    target = row[FEATURES].iloc[0].to_numpy(dtype=float)
    if not np.isfinite(reference).all() or not np.isfinite(target).all():
        raise ValueError("Explanation inputs must be finite")
    count = len(FEATURES)
    rng = np.random.default_rng(42)
    orders = []
    for _ in range(3):
        order = rng.permutation(count)
        orders.extend((order, order[::-1]))

    def probability(values):
        return model.predict_proba(pd.DataFrame(values, columns=FEATURES))[:, 1]

    base = float(probability(reference).mean())
    prediction = float(probability(target.reshape(1, -1))[0])
    contributions = np.zeros(count)
    # Bound each batch to one path rather than materializing all permutations.
    for order in orders:
        state = reference.copy()
        batches = [state.copy()]
        for feature in order:
            state[:, feature] = target[feature]
            batches.append(state.copy())
        probabilities = probability(np.concatenate(batches))
        means = probabilities.reshape(count + 1, len(reference)).mean(axis=1)
        contributions[order] += np.diff(means)
    return contributions / len(orders), base, prediction


def local_explanation(model, background, row):
    values, base, prediction = local_permutation_values(model, background, row)
    contributions = [
        {"feature": feature, "value": float(row.iloc[0][feature]), "shap_value": float(value)}
        for feature, value in zip(FEATURES, values)
    ]
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return {
        "method": "permutation_shap",
        "output_space": "calibrated_probability",
        "base_probability": base,
        "predicted_probability": prediction,
        "additivity_error": float(abs(base + values.sum() - prediction)),
        "contributions": contributions,
        "reference_rows": len(background),
        "permutation_paths": 6,
        "limitations": "Approximate interventional Shapley attribution using six paired permutation paths, not causal evidence.",
    }
