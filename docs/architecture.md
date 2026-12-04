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


## End-to-end data flow

```mermaid
flowchart TD
    A["NYC / Chicago / USGS / custom points"] --> B["Dataset profile + source audit"]
    B --> C["CRS projection and observed history"]
    C --> D["Historical features"]
    D --> E["Eligible labelled panel"]
    D --> F["Feature-only latest snapshot"]
    E --> G["Purged date CV and candidate selection"]
    G --> H["Calibration, thresholds and holdout reports"]
    H --> I["Staged model bundle"]
    F --> I
    I --> J["Manifest and controlled publication"]
    J --> K["Verified artifact services"]
    K --> L["FastAPI routers"]
    L --> M["Streamlit workspaces"]
    L --> N["Evidence selection / Gemini"]
    N --> M
```

The observation window, feature date and target horizon are separate. A feature-only inference snapshot includes history unavailable for completed labels near the observation end. Dataset-specific paths and request-local context prevent accidental model reuse across profiles. Publication manifests bind model, panels and reports to a generation; an incomplete marker or detected mismatch causes a service-unavailable response.

```mermaid
sequenceDiagram
    participant U as Dashboard
    participant A as FastAPI
    participant S as Spatial service
    participant M as Model cache
    U->>A: POST /api/predict/location
    A->>S: Validate dataset and snapshot
    S->>M: Load verified model
    M-->>S: Cached predictor
    S->>S: Project coordinates, resolve exact cell
    S->>M: Predict saved feature row
    M-->>S: Recurrence probability
    S-->>A: Cell, dates, optional SHAP
    A-->>U: Typed response and request ID
```

For missing cells return 404 rather than extrapolating. The diagram describes the implemented service boundaries, not independent network services or a distributed cache.
