# Modelling methodology

The prediction unit is a projected square grid cell observed daily. The label is whether the cell receives at least one new infrastructure complaint during the next 30 days. Grid size and horizon are configurable and should be sensitivity-tested.

## Leakage controls
- NYC timestamps are interpreted in America/New_York local time; coordinates are transformed from EPSG:4326 to a configured metre-based projected CRS (EPSG:32618 by default). The CRS area of use and optional rectangular bounds are validated before aggregation.
- Rolling predictors are shifted by one day and exclude the prediction date.
- Neighbour-cell counts aggregate already-lagged 30-day counts from the eight adjacent cells.
- Labels use only future daily counts; rows without a fully observed horizon are removed.
- Preprocessors are fitted inside each estimator pipeline on training folds only.
- The final 20% chronological holdout is not used for model selection or threshold selection.

## Observation and inference artifacts

Training writes three distinct tables: `cell_day_panel.csv` (labelled training/evaluation rows), `observed_panel.csv` (full observed daily history), and `inference_snapshot.csv` (one feature-only row per known cell on the day after observation ends). The source window is based on the acquisition manifest or the validated unfiltered local input's dates, not the last filtered complaint. The snapshot uses all available history, including the final days that cannot receive complete future labels. To preserve the existing feature and target contract, predictors exclude the feature date and labels cover the subsequent horizon (feature date +1 through +horizon); the feature date itself is excluded. The risk API exposes the exact forecast dates.

`spatial_metadata.json` records CRS, grid size, geographic bounds, horizon, observation/feature dates, sampling method, source hash and snapshot hash. The same metadata is stored with the trained model. The API rejects incompatible or stale artifact combinations rather than silently using the labelled panel. Retrain to migrate existing artifacts.

Zero counts represent no **recorded** events in the available source. Bounded samples and unknown source coverage do not establish true absence. The current cell universe is defined by locations observed across the input period; formal temporal and spatial leakage controls, including this retrospective cell selection, remain a Phase 4 evaluation task.

## Validation and model selection
The training period is evaluated with expanding-window `TimeSeriesSplit` folds built from unique calendar dates, so all cells from one date remain in the same fold. Logistic regression, random forest, and histogram gradient boosting are compared using mean temporal-CV PR-AUC. The model with the highest mean CV PR-AUC is selected; the final chronological holdout is then used once for reporting generalization metrics.

A prior-probability `DummyClassifier` is reported as a baseline. Reports include precision, recall, F1 at 0.5, PR-AUC, ROC-AUC where defined, Brier score, and CV mean/std. A separate operating threshold is selected from the chosen model's out-of-fold training-period precision-recall curve by maximizing F1, and its holdout precision/recall/F1 are reported separately.

## Risk bands and explainability
The API's Low/Medium/High labels are cohort-relative bands derived from the 50th and 80th percentiles of temporal out-of-fold training probabilities. They are not absolute calibrated risk thresholds and are not infrastructure severity ratings. The numeric recurrence probability remains the model output. Permutation importance is computed on the untouched holdout using average precision; negative importance means shuffling a feature did not harm (and may improve) holdout score.

## Known limitations
The default projection and ingestion source are NYC-specific; projected grid CRS is configurable, while domain-specific ingestion remains NYC-oriented. DBSCAN uses haversine distance by default, or an explicitly configured metric CRS. Complaint recurrence is not defect severity. The initial chronological evaluation does not fully remove spatial dependence between nearby cells; spatially blocked validation and probability calibration are important next steps. Model performance and risk bands should not be used for operational maintenance decisions without local engineering review.
