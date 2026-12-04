# Architecture

```mermaid
flowchart LR
 A[Public 311 source] --> B[Validation and cleaning]
 B --> C[Projected spatial cells]
 C --> D[Lagged features and forward labels]
 D --> E[Model benchmark and evaluation]
 E --> F[Persisted model artifact]
 F --> G[FastAPI inference]
 G --> H[Streamlit analytical dashboard]
 E --> I[Explainability and reports]
 I --> G
 G --> J[Optional grounded GenAI]
```

Training runs offline. The API loads the saved model; dashboard requests never retrain models. This is an analytical tool, not an infrastructure severity detector or engineering diagnosis.

## Backend organization (Phase 7)

```text
backend/main.py          application factory, request correlation and error handling
backend/core.py          request-local dataset context and paths
backend/middleware.py    bounded body reader
backend/schemas.py       Pydantic request/response contracts
backend/routes/          catalog, models, analytics, spatial, analyst
backend/services/        model loading, artifact readers, snapshot integrity, location and historical analytics
backend/cache.py         bounded thread-safe file-fingerprint LRU cache
```

The dataset context is request-local; the model cache uses the resolved model path, not a global current model. Coordinate inference uses verified snapshot rows and refuses unknown cells. Liveness is independent of model availability, while readiness checks required inference and evaluation artifacts. Existing URLs remain stable, with new metadata, readiness and coordinate endpoints. Logs include request ID, method, path, dataset, status and duration, without request bodies or query-string content. The API remains a research/portfolio service and is not an operational hazard alert system.

## Read-only GenAI evidence selection (Phase 8)

`backend/services/analyst.py` retrieves topic-specific data from the selected dataset's existing services. `geopulse/genai/facts.py` derives deterministic statements, `grounding.py` bounds the inventory and validates selected IDs, and `provider.py` handles stateless Gemini transport. The server renders only its own factual statements; the provider cannot change model inputs, artifacts, predictions or numerical values. `dashboard/analyst_view.py` exposes topic/date/location controls, source references and separate fallback/insufficient states. The analyst performs no arbitrary code execution or autonomous actions.

## Dashboard composition (Phase 9)

`dashboard/app.py` initializes dataset selection and renders one of ten analytical workspaces. `dashboard/session.py` composes dataset-scoped request URLs and reuses successful GET responses only within the current rerun. `dashboard/views/` holds focused presentation modules; `theme.py`, `maps.py`, `uploads.py` and `ml_charts.py` share visual, map, validation and evaluation logic. Uploads are restricted to bounded coordinate-only exploratory clustering. The dashboard does not fit models or persist training artifacts. The CI browser workflow verifies a local dashboard against saved real-data artifacts without deploying.
