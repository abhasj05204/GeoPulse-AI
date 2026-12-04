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
The training period is evaluated with expanding-window purged `TimeSeriesSplit` folds built from unique calendar dates, so all cells from one date remain in the same fold. Logistic regression, random forest, and histogram gradient boosting are compared using mean temporal-CV PR-AUC. The model with the highest mean CV PR-AUC is selected; the final chronological holdout is then used once for reporting generalization metrics.

The baseline report includes a prior-probability DummyClassifier and a stationary Poisson event-rate heuristic, using the prior 30-day daily mean and the configured horizon. Reports distinguish uncalibrated candidate metrics from calibrated selected-model metrics, including average precision (reported as PR-AUC), ROC-AUC where defined, Brier score and log loss. Purged out-of-fold development predictions fit a sigmoid calibration map and select an F1-maximizing threshold (ties favor higher thresholds). Calibration and threshold selection reuse the same development OOF rows, so their fitted-development performance is not an independent estimate; the outer holdout is untouched. Calibration may worsen holdout scores, so raw and calibrated metrics are both reported.

## Risk bands and explainability
The API's Low/Medium/High labels are cohort-relative bands derived from the 50th and 80th percentiles of calibrated purged temporal out-of-fold training probabilities. They are not absolute risk thresholds and are not infrastructure severity ratings. The numeric recurrence probability is the sigmoid-calibrated selected-model output. Permutation importance is computed on the untouched holdout using average precision; negative importance means shuffling a feature did not harm (and may improve) holdout score.

## Known limitations
The default projection and ingestion source are NYC-specific; projected grid CRS is configurable, while domain-specific ingestion remains NYC-oriented. DBSCAN uses haversine distance by default, or an explicitly configured metric CRS. Complaint recurrence is not defect severity. Spatial dependence is not removed by chronological validation alone. A separate, fixed logistic-regression stress test uses disjoint five-by-five-cell blocks, a one-cell exclusion buffer, and the same purged development/future holdout dates. It evaluates transfer to held-out blocks rather than the selected production model. Legitimate prior neighbour observations remain available; results do not prove geographical independence. Insufficient spatial folds are explicitly reported. Model performance and risk bands should not be used for operational maintenance decisions without local engineering review.

Historical Phase 1–3 metrics were produced with an earlier protocol and are not directly comparable to corrected metrics. Changes to sampling, eligibility, date splits and calibration all affect the evaluation cohort.
