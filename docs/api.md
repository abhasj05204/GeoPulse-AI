# API reference

Run locally with `uvicorn backend.main:app --reload`. Interactive OpenAPI documentation is available at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service and model-artifact status |
| GET | `/api/model` | Model name, feature contract, decision threshold, and validation-derived risk bands |
| GET | `/api/performance` | Chronological holdout and temporal CV evaluation, including prior baseline |
| GET | `/api/explain` | Holdout permutation feature importance |
| GET | `/api/explain/shap` | Approximate global SHAP on a bounded holdout sample |
| POST | `/api/explain/prediction` | Local calibrated-probability SHAP contributions (same request as prediction) |
| GET | `/api/evaluation/curves` | Holdout ROC, PR, calibration curves and operating confusion matrix |
| GET | `/api/anomalies` | Latest cell-level Isolation Forest scores and flags |
| GET | `/api/analytics/summary` | Processed panel and spatial-cell summary |
| GET | `/api/analytics/trends` | Daily complaint counts from observed history (legacy labelled fallback) |
| GET | `/api/risks` | Latest feature-only snapshot predictions, forecast dates and map coordinates |
| POST | `/api/predict` | Recurrence probability for engineered cell features |
| POST | `/api/hotspots` | DBSCAN clusters for supplied coordinates |
| POST | `/api/ai/ask` | Natural-language question grounded in current model and spatial evidence |
| POST | `/api/ai/summary` | Gemini summary grounded in caller-supplied evidence |

Prediction request example (values are illustrative):

```json
{"features":{"count_7d":2,"count_30d":8,"count_90d":18,"mean_daily_30d":0.267,"days_since_last":4,"neighbor_count_30d":12,"day_of_week":1,"month":6,"x_km":580,"y_km":4500}}
```

Use the same grid size, projection, and feature pipeline as model training. Low/Medium/High labels are relative bands derived from temporal out-of-fold probabilities, not calibrated absolute risk or defect severity. A 503 response indicates a missing artifact, data panel, or external credential; 422 indicates invalid input.

`/api/risks` requires the new inference snapshot and matching spatial metadata stored in the model. Old models must be retrained; the API returns 503 instead of silently serving outdated labelled rows. `as_of` is the feature date, `observed_through` is the last observation date, and `forecast_start`/`forecast_end` describe the actual inclusive prediction window. `/api/hotspots` uses geographic haversine distance by default and optionally accepts `crs` for a suitable metre-based projection.

Advanced endpoints require Phase 5 model artifacts. A missing SHAP reference, anomaly detector, or diagnostic report returns 503. Local SHAP explains the calibrated probability, not engineering severity. Anomaly flags represent unusual activity relative to the development distribution, not confirmed incidents. The anomaly map uses the same validated snapshot and metadata as the risk map.
