# Model card: recorded-event recurrence

## Intended use

GeoPulse is a research and portfolio system for studying recorded-event recurrence within known projected grid cells. Its output is a model-estimated probability of at least one recorded event in a defined historical target window. Use it for exploratory comparisons and model interpretation. Do not use it as an engineering inspection, public safety alert, earthquake forecast or real-time incident detector.

## Data and models

| Dataset | Cohort | Geography and horizon | Evaluation |
|---|---|---|---|
| NYC 311 | Configured infrastructure requests | EPSG:32618; 1 km cells; 30 days in benchmark | Bounded nine-month 2025 sample |
| USGS | Catalogue earthquakes magnitude at least 2.0 | EPSG:32611; 20 km cells; 14 days | Fixed 2024 southern California-area query |
| Chicago 311 | Configured street infrastructure requests | EPSG:32616; configurable grid/horizon | Adapter tested; upstream 503, no real benchmark |
| Custom | Explicit schema, event definition, CRS and timezone | Dataset-specific | Must be independently trained and evaluated |

Models compare Logistic Regression, Random Forest, Histogram Gradient Boosting and XGBoost. Selection is based on mean purged temporal development CV average precision, not highest holdout score. Probability calibration and operating threshold are derived from development out-of-fold predictions. See [methodology](methodology.md).

## Verified performance

| Selected model | Holdout AP | ROC-AUC | Brier |
|---|---:|---:|---:|
| NYC Logistic Regression | 0.5730 | 0.6803 | 0.2259 |
| USGS Random Forest | 0.3243 | 0.7483 | 0.0878 |

These are separate historical experiments, not comparable scores on a shared population. The NYC Phase 5 comparison reused the Phase 4 holdout; the USGS Phase 10 retraining reused the Phase 6 source. Neither is fresh external generalization evidence. See [results](results.md) for run links and uncalibrated candidate metrics.

## Inputs and outputs

Historical activity windows, neighbouring-cell counts, recency, calendar features and projected positions form the feature contract. Coordinate inference resolves an exact known cell and uses saved snapshot features. Unknown cells are rejected. The output includes recurrence probability, relative risk band and model identity; dates and event definition accompany spatial outputs. Bands are based on development probability quantiles, not physical severity thresholds.

## Risks and limitations

- Sampling, reporting behaviour, source coverage and changing service practices can distort the target. Absence of records does not establish absence of incidents.
- Chronological purging reduces label leakage; spatial block diagnostics probe geographic transfer but cannot eliminate dependence.
- Calibration can worsen holdout Brier score, as in the NYC benchmark. Do not assume calibrated probabilities are reliable in another period or city.
- Isolation Forest flags statistical unusualness, not verified anomalies. No ground-truth anomaly classification accuracy is reported.
- SHAP and permutation importance explain model behavior, not causes; local SHAP is a bounded approximation.
- No formal subgroup fairness audit, external prospective validation, operational decision validation or production capacity certification was performed.
- Gemini selects server-authored evidence. Selection may be irrelevant or incomplete; live provider verification is pending.

## Maintenance

Train independently for new datasets and observation periods. Inspect source audit, feature schema, temporal split, baseline, calibration, spatial diagnostics and integrity manifest before use. Store only trusted generated joblib files; do not load untrusted serialized artifacts. See [quality](quality.md) and [release checklist](release-checklist.md).

Deployment note: global SHAP reports retain the training-time SHAP library estimator. Local serving uses a memory-bounded interventional Shapley approximation with six deterministic paired forward/reverse permutation paths and the saved development background. Local values can differ from the library approximation; their sum plus the reference probability equals the explained probability within numerical tolerance.
