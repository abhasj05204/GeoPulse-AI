# GeoPulse AI
### Predict. Prioritize. Prevent.

GeoPulse AI is a geospatial machine-learning project that analyses urban infrastructure service requests, detects complaint hotspots, estimates 30-day recurrence risk by spatial cell, and explains model outputs using evidence-grounded Generative AI.

## Strict project scope

1. **ML pipelines:** multi-dataset civic-event acquisition, CSV/Point GeoJSON normalization, validation, dataset-specific category filtering, projected spatial aggregation, leakage-aware temporal and neighboring-cell features, model benchmarking, date-blocked cross-validation, Optuna tuning, XGBoost benchmarking, probability calibration, Isolation Forest, permutation importance and SHAP.
2. **Backend APIs:** FastAPI endpoints for inference, spatial clustering, cell risk maps, evaluation curves, anomaly maps, local explanations, and optional Gemini-based analytical questions.
3. **Analytical dashboard:** Streamlit views for model metrics, feature importance, interactive risk maps, DBSCAN hotspot exploration, model diagnostics, anomaly maps, local SHAP explanations and evidence-grounded AI answers.

No marketing website, authentication, user accounts, subscriptions, payment systems, or unrelated CRUD application is included.

## Architecture

```mermaid
flowchart LR
  A[NYC 311 public data] --> B[Validation and infrastructure filtering]
  B --> C[Projected spatial cells]
  C --> D[Temporal and neighbor features]
  D --> E[Chronological CV and holdout evaluation]
  E --> F[Saved model and reports]
  F --> G[FastAPI]
  G --> H[Streamlit dashboard]
  G --> I[Gemini evidence-grounded analyst]
```

See [methodology](docs/methodology.md), [dataset notes](docs/datasets.md), [real-data results](docs/results.md), [API reference](docs/api.md), [GenAI design](docs/genai.md), and [deployment guide](docs/deployment.md).

## Local setup

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Copy `.env.example` to `.env`. The NYC Open Data token is optional for small downloads. A Gemini API key is needed only for the AI analyst.

## Inspect, acquire, and train

Inspect a raw dataset to verify complaint category values:

```bash
python scripts/inspect_data.py data/raw/nyc311.csv
```

Acquire a bounded, daily-stratified NYC 311 sample and train:

```bash
python scripts/train.py --start 2025-01-01 --end 2025-10-01 --limit 45000 --cell-size-m 1000
```

To tune histogram gradient boosting and Random Forest with Optuna:

```bash
python scripts/train.py --input data/raw/nyc311.csv --cell-size-m 1000 --tune --trials 15
```

The default modelling cohort is restricted to configured infrastructure complaint types. Override with `--complaint-types` or `GEOPULSE_INFRA_TYPES` after inspecting source categories. Model selection uses mean temporal cross-validation PR-AUC; the final chronological holdout is reserved for reporting. Risk bands are relative quantiles of out-of-fold training probabilities, not fixed severity levels. The pipeline writes separate training, observed and inference panels, spatial metadata, the calibrated model with anomaly detector and explanation reference, evaluation metrics, diagnostic curves, permutation importance and global SHAP reports locally. Raw data and binary artifacts are excluded from Git.

## Run the API and dashboard

Terminal 1:

```bash
uvicorn backend.main:app --reload
```

Terminal 2:

```bash
streamlit run dashboard/app.py
```

FastAPI Swagger documentation is at `/docs`. Set `GEOPULSE_API_URL` if the API is not at `http://127.0.0.1:8000`.

## Tests

```bash
pytest
```

GitHub Actions installs dependencies, installs the package in editable mode, and runs the test suite on pull requests and pushes to `main` and `develop`. A separate workflow performs a bounded real-data training smoke run and can upload the model, panel, and evaluation artifacts.

## Interpretation and limitations

NYC, Chicago and a bounded USGS earthquake catalogue have built-in profiles. Custom event datasets require a JSON schema mapping, timezone and suitable projected CRS. Models are trained independently; see [dataset notes](docs/datasets.md). The model estimates complaint recurrence, not defect severity or engineering risk. Low/Medium/High bands are cohort-relative and not calibrated absolute probabilities. Purged chronological CV, buffered spatial-block diagnostics and probability calibration are implemented. They do not eliminate all spatial dependence or establish operational readiness; a new independent time period and local review are needed. OSM enrichment is not implemented in this version. Performance metrics must come from a documented real-data run; synthetic test fixtures are not performance evidence.

For data provenance, the downloader saves a SHA-256 acquisition manifest alongside the raw CSV. The training command writes `data/processed/source_audit.json` automatically. Use `--full` instead of `--limit` to acquire all geocoded records over the selected date range. Bounded samples do not establish true zero-event days; see [dataset notes](docs/datasets.md) for limitations.

The [advanced benchmark workflow](.github/workflows/advanced-benchmark.yml) reuses the saved Phase 4 evaluation cohort for a controlled comparison. The holdout is reused for development comparison and is not an independent external validation set. See [advanced diagnostic methodology](docs/methodology.md).

## Multi-dataset training

NYC remains the default. Train Chicago with `python scripts/train.py --dataset chicago311 --start 2025-01-01 --end 2025-10-01 --limit 45000 --cell-size-m 1000 --tune --trials 3`. For a custom CSV or Point GeoJSON, supply `--dataset`, `--dataset-config` and `--input`; see [example profile](configs/indore.example.json). Separate artifact folders prevent cross-dataset model reuse. Select the trained dataset from the dashboard sidebar or use `?dataset=chicago311` on API requests. This is a reusable event-recurrence pipeline, not a universal model for every geospatial task.

The USGS historical catalogue experiment demonstrates portability to a different event domain: `python scripts/train.py --dataset usgs_socal --start 2024-01-01 --end 2025-01-01 --full --cell-size-m 20000 --horizon-days 14`. This predicts recurrence of recorded catalogue events in an experimental holdout, **not** earthquakes or seismic hazard for operational use. See the [dataset limitations](docs/datasets.md).

### Backend refinement

FastAPI now exposes tagged modular routes, dataset metadata and readiness checks, cached model/report loading with file-change invalidation, validated coordinate-based predictions, risk filtering and date-filtered analytics. The dashboard can request a recurrence estimate directly from a known grid cell's geographic coordinates. See [API contract](docs/api.md) and [backend architecture](docs/architecture.md). The [real artifact API smoke workflow](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47392586311) verifies the Phase 6 USGS model without deployment.

### Grounded generative AI analyst

Ask questions about dataset-specific risk zones, recorded trends, model evaluation, feature importance, unusual activity and exact known grid cells. Gemini selects evidence IDs; GeoPulse validates the selection and renders deterministic facts with citations and mandatory limitations. Without an available Gemini provider, a labelled local evidence fallback remains usable. See [GenAI integration](docs/genai.md) for configuration, verification and interpretation limits.

### GeoPulse Intelligence Studio

The redesigned Streamlit dashboard provides ten dedicated workspaces, a dark glassmorphism theme, dataset-aware navigation, MapLibre risk and anomaly maps, CSV/Point GeoJSON clustering, coordinate predictions, temporal filters, ML diagnostics and grounded AI explanations. See [dashboard usage and interpretation](docs/dashboard.md). The active view is rendered on demand; the backend remains the source of analytical results.

### Quality and release checks

Development checks now include branch-aware coverage, dependency and static security scans, and a real-data retraining/API/Chromium regression workflow. Install `pip install -e ".[dev]"` before running tests. Newly trained CLI bundles include a generation manifest and file hashes; the API rejects incomplete or inconsistent publications. See [quality assurance and release checks](docs/quality.md).
