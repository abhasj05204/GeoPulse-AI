"""Tune histogram gradient boosting using chronological validation folds."""
import json
from pathlib import Path

import optuna
from sklearn.ensemble import HistGradientBoostingClassifier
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
