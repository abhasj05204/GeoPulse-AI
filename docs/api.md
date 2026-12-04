# API reference

Run locally with `uvicorn backend.main:app --reload`. Interactive OpenAPI documentation is available at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/datasets` | Available built-in and locally trained dataset profiles |
| GET | `/api/features/sample` | Example engineered features from the selected dataset's verified snapshot |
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

## Dataset selection

Use `?dataset=chicago311` (or a registered custom dataset ID) on model, analytics, risk, anomaly, explanation and AI routes. Without a parameter, NYC is the default for compatibility. `/api/datasets` lists dataset IDs, CRS, timezone, event names, observation dates and model-file availability. An unknown ID returns 404; missing artifacts return 503. Local training and ingestion remain CLI operations; the dashboard selects existing dataset artifacts, not arbitrary remote files. Each model is trained independently, and prediction inputs must use the selected dataset's CRS, grid and horizon.

## Phase 7 API contract

The API uses five tagged routers (datasets, models and explanations, analytics, spatial intelligence, and AI analyst) with shared dataset context and artifact/model services. `GET /api/health` is liveness; `GET /api/ready?dataset=...` checks that the verified model, spatial snapshot, evaluation and permutation-importance artifacts are available. `GET /api/datasets/metadata?dataset=...` returns spatial metadata and a bounded source-quality summary, requiring matching source fingerprints.

### Coordinate-based prediction

`POST /api/predict/location?dataset=usgs_socal` accepts a WGS84 latitude/longitude and optional `include_explanation` (false by default). For example:

```json
{"latitude": 34.0, "longitude": -117.0, "include_explanation": true}
```

Coordinates are projected using the trained CRS and assigned by the same floor/grid-size rule as training. The endpoint uses the exact cell's verified inference feature row; no nearest-cell extrapolation or invented history. Unknown cells return 404, coordinates outside bounds or CRS return 422, and missing/inconsistent artifacts return 503. The example is illustrative, not a confirmed known cell. Use `/api/features/sample` to obtain a known cell centre. The response includes requested coordinates, matched cell centre and indices, feature values, recurrence probability, relative risk band, model name, historical observation and forecast dates, and optional local SHAP explanation. For a USGS dataset this is historical recorded-catalogue recurrence, not an earthquake forecast.

### Filters and request limits

- `/api/analytics/trends` accepts inclusive `start` and `end` ISO dates. A range without data returns an empty list. Counts describe recorded events, not total real-world incidence.
- `/api/risks` accepts `risk_level=Low|Medium|High`, `limit` (1–10000) and `offset` (nonnegative), returning total/matched/returned cell counts. Without filters all cells are returned for existing dashboard compatibility. Ordering is decreasing probability with cell-index tie breaks. Pagination currently reduces response size, not the number of model predictions computed.
- Manual prediction and local explanation accept exactly the selected model feature names, finite values, nonnegative historical counts, ordered count windows and valid calendar fields. Hotspot requests accept 2–10000 points, epsilon >0 and <=100000 metres, and min_samples 2–10000. Extra point properties are intentionally discarded; other unknown body fields are rejected.
- JSON request bodies are capped at 2 MiB before parsing. All API responses include a generated `X-Request-ID`. Validation errors retain field locations and messages but omit raw input; unexpected failures return a generic 500. Dataset-specific 404 and 503 responses are distinct from invalid input.

### Artifact caching and security

Each API process maintains bounded LRU caches: four loaded models, four parsed inference snapshots, eight CSV panels and 24 JSON reports. Cache entries are keyed by file path and loader identity, with file identity, size and nanosecond modification/change times checked on each access. Replacement/deletion invalidates cached data; loading is synchronized. Snapshots retain the original SHA-256 integrity check and verify geometry, dates, finite features and model metadata. Restarting a process clears caches. Install only trusted locally generated joblib artifacts; no endpoint accepts model uploads. Training writes are not transactional across files; stage coherent artifacts before serving, and expect 503 during mismatched updates. Caching is per worker, not a distributed cache. No authentication, distributed rate limiting, production load testing or live deployment is introduced by this phase.

## Grounded AI analyst (Phase 8)

`GET /api/ai/status` reports key configuration and fallback availability. `POST /api/ai/ask` accepts `question`, optional `topic` (`auto`, `risk`, `trends`, `model`, `importance`, `anomalies`, `location`), inclusive `start`/`end` for trends, or `location` containing WGS84 latitude/longitude for exact-cell explanation. Unknown cells return 404. All normal answers include `summary`, `status`, `mode`, sanitized provider outcome, selected `citations` and the full `evidence_used` inventory. Missing Gemini credentials and provider failures return a labelled local fallback with HTTP 200; no-provider and insufficient-evidence states are distinct. `/api/ai/summary` labels caller-supplied evidence unverified. See [GenAI contract](genai.md) for limitations and data handling.
