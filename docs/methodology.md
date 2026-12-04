# Modelling methodology

The prediction unit is a projected square grid cell observed daily. The label is whether the cell receives at least one new infrastructure complaint during the next 30 days. Grid size and horizon are configurable and should be sensitivity-tested.

## Leakage controls
- NYC timestamps are interpreted in America/New_York local time; coordinates are transformed from EPSG:4326 to a configured metre-based projected CRS (EPSG:32618 by default). The CRS area of use and optional rectangular bounds are validated before aggregation.
- Rolling predictors are shifted by one day and exclude the prediction date.
- Neighbour-cell counts aggregate already-lagged 30-day counts from the eight adjacent cells.
- Labels use only future daily counts; rows without a fully observed horizon are removed.
- Preprocessors are fitted inside each estimator pipeline on training folds only.
- The final 20% of unique calendar dates is held out. Every training label must end strictly before the first validation or holdout feature date; overlapping labels are purged using actual calendar days, including in tuning.

## Observation and inference artifacts

Training writes three distinct tables: `cell_day_panel.csv` (labelled training/evaluation rows), `observed_panel.csv` (full observed daily history), and `inference_snapshot.csv` (one feature-only row per known cell on the day after observation ends). The source window is based on the acquisition manifest or the validated unfiltered local input's dates, not the last filtered complaint. The snapshot uses all available history, including the final days that cannot receive complete future labels. To preserve the existing feature and target contract, predictors exclude the feature date and labels cover the subsequent horizon (feature date +1 through +horizon); the feature date itself is excluded. The risk API exposes the exact forecast dates.

`spatial_metadata.json` records CRS, grid size, geographic bounds, horizon, observation/feature dates, sampling method, source hash and snapshot hash. The same metadata is stored with the trained model. The API rejects incompatible or stale artifact combinations rather than silently using the labelled panel. Retrain to migrate existing artifacts.

Zero counts represent no **recorded** events in the available source. Bounded samples and unknown source coverage do not establish true absence. A labelled cell-day is eligible only after its first recorded event is observable. The observed history retains all counts for descriptive analytics, but future cell discovery cannot select earlier training rows. The inference snapshot includes all known cells.

## Validation and model selection
The training period is evaluated with expanding-window purged `TimeSeriesSplit` folds built from unique calendar dates, so all cells from one date remain in the same fold. Logistic regression, random forest, XGBoost and histogram gradient boosting are compared using mean temporal-CV PR-AUC. The model with the highest mean CV PR-AUC is selected. HGB and Random Forest can be tuned with seeded Optuna searches on the same purged development folds. XGBoost uses a fixed CPU histogram configuration. The final chronological holdout is reserved for reporting; repeated phase comparisons reuse it and are not independent generalization evidence.

The baseline report includes a prior-probability DummyClassifier and a stationary Poisson event-rate heuristic, using the prior 30-day daily mean and the configured horizon. Reports distinguish uncalibrated candidate metrics from calibrated selected-model metrics, including average precision (reported as PR-AUC), ROC-AUC where defined, Brier score and log loss. Purged out-of-fold development predictions fit a sigmoid calibration map and select an F1-maximizing threshold (ties favor higher thresholds). Calibration and threshold selection reuse the same development OOF rows, so their fitted-development performance is not an independent estimate; the outer holdout is untouched. Calibration may worsen holdout scores, so raw and calibrated metrics are both reported.

## Risk bands and explainability
The API's Low/Medium/High labels are cohort-relative bands derived from the 50th and 80th percentiles of calibrated purged temporal out-of-fold training probabilities. They are not absolute risk thresholds and are not infrastructure severity ratings. The numeric recurrence probability is the sigmoid-calibrated selected-model output. Permutation importance is computed on the untouched holdout using average precision; negative importance means shuffling a feature did not harm (and may improve) holdout score.

## Known limitations
The default projection and ingestion source are NYC-specific; projected grid CRS is configurable, with independent built-in source adapters for NYC 311, Chicago 311 and USGS. DBSCAN uses haversine distance by default, or an explicitly configured metric CRS. Complaint recurrence is not defect severity. Spatial dependence is not removed by chronological validation alone. A separate, fixed logistic-regression stress test uses disjoint five-by-five-cell blocks, a one-cell exclusion buffer, and the same purged development/future holdout dates. It evaluates transfer to held-out blocks rather than the selected production model. Legitimate prior neighbour observations remain available; results do not prove geographical independence. Insufficient spatial folds are explicitly reported. Model performance and risk bands should not be used for operational maintenance decisions without local engineering review.

Historical Phase 1–3 metrics were produced with an earlier protocol and are not directly comparable to corrected metrics. Changes to sampling, eligibility, date splits and calibration all affect the evaluation cohort.

## Advanced ML diagnostics

- Isolation Forest uses six lagged activity features (excluding spatial coordinates and calendar features) and is fitted only on purged development rows. A 95th-percentile development score is the reference threshold; scores above it are flagged. The holdout flagged fraction is descriptive, not anomaly accuracy. There are no independently labelled anomalies in this dataset.
- Permutation SHAP explains the final calibrated probability, including preprocessing and sigmoid calibration. It uses 16 deterministic development reference rows, three approximate permutation cycles, and at most 24 deterministic holdout rows for the global report. Local contributions sum to the probability minus the reference probability, within numerical tolerance. This is a deliberately bounded approximation; correlated features can share attribution, and importance does not establish causality.
- `evaluation_curves.json` includes holdout ROC and precision-recall curves (up to 400 points), quantile-bin reliability diagrams for raw and calibrated predictions, and the confusion matrix at the development-derived operating threshold. The aggregate metrics still use every holdout row.
- The advanced benchmark reuses the saved Phase 4 panel, metadata, horizon, holdout and HGB parameters rather than downloading a different sample. This is a development comparison on a reused holdout, not a new independent test. Verify against a later unseen time period before claiming generalization improvements.

## Dataset portability

Profiles define native schema, timezone, projected CRS, event definition and optional bounds. The feature/target implementation is reused, but the model, tuning, calibration, anomaly reference, SHAP reference and evaluation artifacts are independently fitted per dataset. Canonical field names are retained internally for compatibility; the actual cohort and event interpretation appear in metadata. Cross-city validation here means successful independent training and evaluation, not zero-shot transfer of one fitted model to another city.
