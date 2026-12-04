"""Chronological benchmark with CV-only selection and validation-derived thresholds."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from geopulse.config import ARTIFACTS
from geopulse.features.panel import FEATURES
from geopulse.models.anomaly import fit_anomaly_detector, anomaly_summary
from geopulse.models.explanations import explanation_background, global_explanation
from geopulse.models.diagnostics import evaluation_diagnostics
from geopulse.models.calibration import SigmoidCalibratedClassifier
from geopulse.models.thresholds import choose_thresholds
from geopulse.models.spatial_validation import spatial_block_validation
from geopulse.models.metrics import historical_frequency_probability, probability_metrics
from geopulse.models.validation import (
    chronological_holdout, temporal_cv_scores, temporal_oof_predictions, validate_model_panel,
)


def train_models(
    panel: pd.DataFrame,
    output_dir: str | Path = ARTIFACTS,
    tuned_params: dict | None = None,
    spatial_metadata: dict | None = None,
    horizon_days: int = 30,
    rf_params: dict | None = None,
    generate_shap: bool = True,
) -> dict:
    validate_model_panel(panel)
    if spatial_metadata is not None and spatial_metadata["horizon_days"] != horizon_days:
        raise ValueError("Training horizon does not match spatial metadata")
    train, test, cutoff, purged = chronological_holdout(panel, horizon_days)

    Xtr, ytr = train[FEATURES], train.target.astype(int)
    Xte, yte = test[FEATURES], test.target.astype(int)
    hgb_params = {
        "max_iter": 150,
        "learning_rate": 0.08,
        "random_state": 42,
        **(tuned_params or {}),
    }
    candidates = {
        "logistic_regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                **{
                    "n_estimators": 200, "min_samples_leaf": 3,
                    "class_weight": "balanced", "random_state": 42, "n_jobs": 2,
                    **(rf_params or {}),
                },
            )),
        ]),
        "xgboost": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.07,
                subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                eval_metric="logloss", random_state=42, n_jobs=2,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(**hgb_params)),
        ]),
    }

    reports = {}
    for name, model in candidates.items():
        cv = temporal_cv_scores(model, train, n_splits=3, horizon_days=horizon_days)
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        pred = prob >= 0.5
        metrics = {
            "precision_at_0_5": float(precision_score(yte, pred, zero_division=0)),
            "recall_at_0_5": float(recall_score(yte, pred, zero_division=0)),
            "f1_at_0_5": float(f1_score(yte, pred, zero_division=0)),
            **probability_metrics(yte, prob),
            "cv_pr_auc_mean": float(np.mean(cv)) if cv else None,
            "cv_pr_auc_std": float(np.std(cv)) if cv else None,
            "cv_folds": len(cv),
        }
        reports[name] = metrics

    valid_models = [name for name, m in reports.items() if m["cv_pr_auc_mean"] is not None]
    if not valid_models:
        raise ValueError("Temporal CV produced no valid folds; increase the date range or sample size")

    # Model selection and operating thresholds use training-period folds.
    best = max(valid_models, key=lambda name: reports[name]["cv_pr_auc_mean"])
    selected = candidates[best]
    oof_y, oof_prob = temporal_oof_predictions(selected, train, n_splits=3, horizon_days=horizon_days)
    if len(oof_y) == 0:
        raise ValueError("No out-of-fold predictions available for threshold selection")

    raw_probability = selected.predict_proba(Xte)[:, 1]
    selected = SigmoidCalibratedClassifier(selected).fit(Xtr, ytr)
    selected.calibrate(oof_y, oof_prob)
    calibrated_oof = selected.transform_probabilities(oof_prob)
    decision_threshold, risk_thresholds = choose_thresholds(oof_y, calibrated_oof)
    probability = selected.predict_proba(Xte)[:, 1]
    calibration = {
        "method": "sigmoid_logit_on_purged_oof",
        "oof_rows": len(oof_y),
        "raw_holdout_brier": float(brier_score_loss(yte, raw_probability)),
        "calibrated_holdout_brier": float(brier_score_loss(yte, probability)),
        "raw_holdout_pr_auc": probability_metrics(yte, raw_probability)["pr_auc"],
        "calibrated_holdout_pr_auc": probability_metrics(yte, probability)["pr_auc"],
        "threshold_data": "same development OOF rows as calibration; holdout untouched",
    }
    predicted = probability >= decision_threshold
    operating = {
        "decision_threshold": decision_threshold,
        "precision": float(precision_score(yte, predicted, zero_division=0)),
        "recall": float(recall_score(yte, predicted, zero_division=0)),
        "f1": float(f1_score(yte, predicted, zero_division=0)),
    }
    baseline_model = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    baseline_prob = baseline_model.predict_proba(Xte)[:, 1]
    baseline = {
        "positive_rate_train": float(ytr.mean()),
        "positive_rate_test": float(yte.mean()),
        **probability_metrics(yte, baseline_prob),
    }

    historical = historical_frequency_probability(test["mean_daily_30d"], horizon_days)
    baseline["historical_frequency"] = {
        "method": "poisson_prior_30_day_mean",
        **probability_metrics(yte, historical),
    }
    selected_probability_metrics = probability_metrics(yte, probability)
    spatial_validation = spatial_block_validation(train, test)
    anomaly = fit_anomaly_detector(train)
    anomaly_report = anomaly_summary(anomaly, test)
    background = explanation_background(train) if generate_shap else None
    shap_report = global_explanation(selected, background, test) if generate_shap else None

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if shap_report is not None:
        (out / "shap_importance.json").write_text(json.dumps(shap_report, indent=2), encoding="utf-8")
    elif (out / "shap_importance.json").exists():
        (out / "shap_importance.json").unlink()
    diagnostics = evaluation_diagnostics(yte, raw_probability, probability, decision_threshold)
    (out / "evaluation_curves.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    joblib.dump({
        "model": selected,
        "anomaly_detector": anomaly,
        "explanation_background": background,
        "model_name": best,
        "feature_columns": FEATURES,
        "spatial_metadata": spatial_metadata,
        "cutoff": str(cutoff),
        "horizon_days": horizon_days,
        "decision_threshold": decision_threshold,
        "risk_thresholds": risk_thresholds,
        "calibration": calibration,
    }, out / "recurrence_model.joblib")

    perm = permutation_importance(
        selected, Xte, yte, n_repeats=5, random_state=42,
        scoring="average_precision", n_jobs=-1,
    )
    importance = sorted(
        [
            {"feature": name, "importance_mean": float(mean), "importance_std": float(std)}
            for name, mean, std in zip(FEATURES, perm.importances_mean, perm.importances_std)
        ],
        key=lambda row: row["importance_mean"],
        reverse=True,
    )
    (out / "feature_importance.json").write_text(
        json.dumps({"method": "permutation_importance", "scoring": "average_precision",
                    "features": importance}, indent=2),
        encoding="utf-8",
    )
    report = {
        "best_model": best,
        "spatial_metadata": spatial_metadata,
        "selection_metric": "mean temporal cross-validation PR-AUC",
        "temporal_cutoff": str(cutoff),
        "horizon_days": horizon_days,
        "purged_rows": purged,
        "train_end": str(train.created_date.max()),
        "test_start": str(test.created_date.min()),
        "train_rows": len(train),
        "test_rows": len(test),
        "baseline": baseline,
        "metrics": reports,
        "selected_model_operating_metrics": operating,
        "selected_model_probability_metrics": selected_probability_metrics,
        "spatial_validation": spatial_validation,
        "anomaly_detection": anomaly_report,
        "calibration": calibration,
        "risk_thresholds": risk_thresholds,
    }
    (out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
