"""Tune histogram gradient boosting using chronological validation folds."""
import json
from pathlib import Path

import optuna
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from geopulse.config import ARTIFACTS
from geopulse.models.validation import chronological_holdout, temporal_cv_scores, validate_model_panel


def optimize_hist_gradient_boosting(
    panel, n_trials: int = 15, output_dir: str | Path = ARTIFACTS,
    *, horizon_days: int = 30,
) -> dict:
    if n_trials < 1:
        raise ValueError("n_trials must be positive")

    validate_model_panel(panel)
    training, _, cutoff, purged = chronological_holdout(panel, horizon_days)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_iter": trial.suggest_int("max_iter", 80, 240),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.18, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "l2_regularization": trial.suggest_float(
                "l2_regularization", 1e-4, 10, log=True
            ),
            "random_state": 42,
        }
        estimator = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingClassifier(**params)),
            ]
        )
        scores = temporal_cv_scores(estimator, training, n_splits=3, horizon_days=horizon_days)
        if not scores:
            raise ValueError("Insufficient history for purged tuning folds")
        return sum(scores) / len(scores)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1)

    result = {
        "best_params": {**study.best_params, "random_state": 42},
        "best_cv_pr_auc": float(study.best_value),
        "trials": n_trials,
        "horizon_days": horizon_days,
        "temporal_cutoff": str(cutoff),
        "purged_rows": purged,
    }
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "optimization.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def optimize_random_forest(
    panel, n_trials: int = 15, output_dir: str | Path = ARTIFACTS,
    *, horizon_days: int = 30,
) -> dict:
    """Search forest complexity on the same purged development folds as model selection."""
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    validate_model_panel(panel)
    training, _, cutoff, purged = chronological_holdout(panel, horizon_days)

    def objective(trial: optuna.Trial) -> float:
        estimator = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 100, 300, step=100),
                max_depth=trial.suggest_int("max_depth", 4, 16),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 3, 25),
                max_features=trial.suggest_categorical("max_features", ["sqrt", 0.8]),
                class_weight="balanced", random_state=42, n_jobs=2,
            )),
        ])
        scores = temporal_cv_scores(estimator, training, horizon_days=horizon_days)
        if not scores:
            raise ValueError("Insufficient history for purged tuning folds")
        return sum(scores) / len(scores)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    result = {
        "best_params": {**study.best_params, "random_state": 42},
        "best_cv_pr_auc": float(study.best_value), "trials": n_trials,
        "horizon_days": horizon_days, "temporal_cutoff": str(cutoff),
        "purged_rows": purged,
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rf_optimization.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
