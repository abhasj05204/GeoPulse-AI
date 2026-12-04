# Verified experiments and historical results

For current portfolio claims, use the corrected NYC experiment and USGS reference below. The early benchmark is retained for transparency, not as the current evaluation result.

| Reference | Holdout AP | ROC-AUC | Brier |
|---|---:|---:|---:|
| NYC corrected Logistic Regression | 0.5730 | 0.6803 | 0.2259 |
| USGS Random Forest | 0.3243 | 0.7483 | 0.0878 |

Different domains and horizons are not directly comparable. See [model card](model-card.md) for interpretation.

## Historical experiment: NYC 311, January–June 2025

> Historical protocol only. This experiment predates purged temporal splits, prospective cell eligibility and calibration. Do not use these numbers as current model performance.

**Status: Completed successfully in GitHub Actions, including 10 Optuna trials.**

## Dataset and cohort

- Source: NYC Open Data, 311 Service Requests from 2020 to Present (dataset ID `erm2-nwe9`).
- Query window: 2025-01-01 through 2025-07-01 (end exclusive).
- Bounded sample: 30,000 records; 146 complaint categories observed.
- Coordinate and timestamp validation: 30,000 valid records; 100% latitude and longitude coverage.
- Infrastructure cohort: configured road, streetlight, sidewalk, sewer, water-system, water-leak, and traffic-signal complaint types.
- Spatial aggregation: 1,000 m grid cells, EPSG:32618.
- Prediction target: at least one new complaint in the next 30 days.
- Retained panel: 79,662 cell-day rows; chronological cutoff 2025-04-24.
- Training rows: 63,393. Final holdout rows: 16,269.
- Observed sample dates: 2025-01-01 through 2025-06-21.

This is a bounded, time-slice-stratified sample, not the complete NYC 311 population.

## Model selection

The selected model is Random Forest. Selection used mean PR-AUC across three expanding-window temporal CV folds within the training period. The final chronological holdout was not used for model selection.

| Model | Mean CV PR-AUC | Holdout PR-AUC | Holdout ROC-AUC | Brier score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.4911 | 0.4561 | 0.6240 | 0.2240 |
| Random Forest | **0.6405** | **0.5581** | **0.7297** | **0.1972** |
| Histogram Gradient Boosting (Optuna-tuned) | 0.5988 | 0.5167 | 0.7095 | 0.2053 |
| Prior-probability baseline | — | 0.3308 | — | 0.2270 |

Random Forest holdout PR-AUC is 0.2273 absolute points (about 68.7% relative) above the prior baseline. The holdout positive rate is 0.3308, which is also the PR-AUC of the constant prior baseline.

### Optuna result

Ten trials tuned histogram gradient boosting using expanding-window temporal CV. Best HGB CV PR-AUC was 0.5988; it did not exceed Random Forest's 0.6405 CV PR-AUC, so Random Forest remained selected.

Best HGB parameters:

- `max_iter=187`
- `learning_rate=0.1161`
- `max_leaf_nodes=49`
- `l2_regularization=0.00152`

## Operating point and risk bands

- F1-maximizing operating threshold from temporal out-of-fold predictions: **0.2773**.
- Holdout precision at that threshold: 0.4364.
- Holdout recall at that threshold: **0.8328**.
- Holdout F1 at that threshold: 0.5727.
- Cohort-relative Medium boundary (50th percentile): 0.3814.
- Cohort-relative High boundary (80th percentile): 0.6610.

The operating threshold is for binary recurrence classification. Low/Medium/High are relative probability bands for visualization; neither is an engineering severity classification or calibrated absolute risk.

## Permutation importance

Top holdout features by mean decrease in average precision:

| Feature | Importance |
|---|---:|
| Projected easting (`x_km`) | 0.1057 |
| Projected northing (`y_km`) | 0.0985 |
| Prior 90-day cell count | 0.0776 |
| Adjacent-cell 30-day count | 0.0691 |
| Days since previous complaint | 0.0688 |

The strong coordinate contribution suggests the model captures spatial structure. It also highlights the need for spatially blocked validation before interpreting these results as transferable to unseen neighbourhoods or another city.

## Reproducibility artifact

[Download the trained model, processed panel, evaluation report, feature-importance report, Optuna result, and source audit from the successful GitHub Actions run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/45249192051/artifacts/14855006814).

The artifact is tied to the exact workflow run and source revision. Re-run the workflow after changing the dataset window, complaint cohort, grid size, or model code.

## Limitations

- This is one bounded sample and one chronological holdout, not a production validation.
- Spatial dependence may inflate performance when nearby cells appear across folds.
- The Brier score is reported, but probability calibration has not yet been optimized.
- The NYC projection and complaint taxonomy are not portable to other cities without adaptation.
- Recurrence is not defect severity; maintenance decisions require domain review.

## Corrected Phase 4 benchmark

The nine-month sampled NYC 311 run completed successfully using purged validation and sigmoid calibration: [workflow run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47323650092), [reproducibility artifact](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47323650092/artifacts/15838396443). The selected Logistic Regression model obtained holdout average precision 0.5730, ROC-AUC 0.6803 and calibrated Brier score 0.2259 (raw Brier 0.2188). Calibration did not improve Brier score on that holdout. The Phase 5 benchmark uses the same saved panel; results must be read as a reused-holdout development comparison rather than independent validation.

## Phase 5 controlled comparison

The advanced benchmark completed successfully on the exact Phase 4 saved panel, with matching temporal cutoff, training/holdout counts, horizon and source metadata. It reused the tuned HGB parameters and added a three-trial seeded Random Forest search and a fixed XGBoost candidate.

| Candidate | Mean purged CV average precision | Holdout average precision | Holdout ROC-AUC | Raw Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5234 | 0.5730 | 0.6803 | 0.2188 |
| Tuned Random Forest | 0.5211 | 0.5755 | 0.6926 | 0.2191 |
| XGBoost | 0.5034 | 0.5660 | 0.6859 | 0.2183 |
| Tuned Histogram Gradient Boosting | 0.5189 | 0.5736 | 0.6925 | 0.2135 |

Logistic Regression remains selected because its development CV average precision is highest. The tuned Random Forest improved its holdout average precision from 0.5222 to 0.5755, but changing selection based on holdout results would invalidate the evaluation. The selected model's calibrated holdout metrics remain 0.5730 average precision, 0.6803 ROC-AUC and 0.2259 Brier. There is no demonstrated gain in the selected model's predictive performance from this phase.

Isolation Forest flagged 6,521 of 32,046 holdout cell-days (20.35%) above its development 95th-percentile score threshold. This may indicate distribution change and is not a verified count of infrastructure incidents.

The benchmark includes a global SHAP report, diagnostic curves, the calibrated model and its anomaly detector, and the controlled comparison report. Use the original Phase 4 processed files with the Phase 5 model to preserve matching spatial metadata.

- [Successful Phase 5 workflow](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47386002164)
- [Phase 5 trained model and evaluation artifacts](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47386002164/artifacts/15869276190)
- [Phase 4 input cohort and spatial artifacts](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47323650092/artifacts/15838396443)

This reused-holdout comparison is not new independent validation. A later unseen observation period is needed before claiming improved generalization. Scores describe recorded events in a bounded sample, not all incidents in NYC.

## Phase 6 portability experiments

The initial Chicago 311 live acquisition failed with HTTP 503 from the public endpoint after configured retries: [failed acquisition run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47387638151). Chicago is supported by its native adapter and regression tests; no real-data Chicago scores are asserted. An independent USGS historical catalogue benchmark was configured to validate portability in a different event domain. Its metrics are not comparable to civic complaint metrics because the event population, geography, grid and horizon differ.

### Verified USGS historical catalogue benchmark

- Observation window: January 1, 2024 through January 1, 2025 (end exclusive), UTC.
- Native source: USGS FDSN catalogue, fixed southern California-area rectangle, recorded earthquakes with magnitude >= 2.0.
- 1,486 acquired records; 1,486 valid cohort events.
- 20 km grid, EPSG:32611, 14-day recurrence-label horizon.
- 30,162 development rows, 2,445 purged rows and 13,555 chronological holdout rows.
- Two Optuna trials per tuned model. Random Forest selected by mean purged CV average precision of 0.2826.

| Candidate | Mean purged CV AP | Holdout AP | Holdout ROC-AUC |
|---|---:|---:|---:|
| Logistic regression | 0.2458 | 0.2670 | 0.7071 |
| Random forest | 0.2826 | 0.3243 | 0.7483 |
| XGBoost | 0.2480 | 0.2929 | 0.7328 |
| Histogram gradient boosting | 0.2543 | 0.3109 | 0.7428 |

The calibrated selected model achieved holdout AP 0.3243, ROC-AUC 0.7483, Brier score 0.0878, and log loss 0.3063. The prior baseline AP was 0.1110 and its Brier score was 0.0998. These results concern recorded catalogue event recurrence only, not seismic hazard or real-world earthquake forecasting. The test period is historical and the results are not transferable to other regions or civic domains without independent evaluation.

The workflow also verified real trained-model API routes for model metadata, performance, risks, anomalies, sample features, global SHAP, evaluation curves, and prediction. It uploaded source CSV and acquisition manifest, processed panels, trained artifacts and reports. The successful run used revision 6bcc01d; later commits tightened local magnitude validation, added tests and clarified domain labels without altering this benchmark's reported scores.

- [Successful USGS workflow](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47388968760)
- [USGS reproducibility artifact](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47388968760/artifacts/15868043316)


## Phase 10 release regression

The reference USGS source was retrained from the archived CSV, not reacquired from the live API. The run retained 30,162 development rows, 2,445 purged rows and 13,555 holdout rows with cutoff 2024-10-08. It selected Random Forest and generated a hashed publication bundle. This is reproducibility and integration evidence on the same historical source, not a new independent test set.

The run verified six analyst evidence topics with mocked provider selection, exact-cell inference, SHAP, 40 requests across four local TestClient threads (median 100.46 ms, P95 122.95 ms), ten Chromium workspaces and mobile layout. Live Gemini was explicitly skipped because the secret was absent.

- [Release regression run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403140213)
- [Fresh trained artifacts and actual browser screenshots](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403140213/artifacts/15879625399)
- [Post-merge quality checks](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403605461)
- [Post-merge security audit](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403605151)

See [reproduction guide](reproduce.md) and [model card](model-card.md). Local latency numbers are not production capacity measurements.
