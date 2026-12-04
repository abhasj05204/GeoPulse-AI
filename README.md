# GeoPulse AI

**Geospatial machine learning for recorded-event recurrence intelligence.**

[![Python quality checks](https://github.com/abhasj05204/GeoPulse-AI/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/abhasj05204/GeoPulse-AI/actions/workflows/ci.yml)
[![Security audit](https://github.com/abhasj05204/GeoPulse-AI/actions/workflows/security-audit.yml/badge.svg?branch=develop)](https://github.com/abhasj05204/GeoPulse-AI/actions/workflows/security-audit.yml)

GeoPulse converts timestamped geographic event records into spatial and temporal features, estimates recurrence within a defined horizon, and presents the results through FastAPI and an interactive Streamlit dashboard. An optional Gemini analyst selects evidence from actual model and analytical outputs.

This is an AIML research portfolio project, not an operational hazard alert system or a SaaS platform. Each dataset has its own trained model and evaluation artifacts.

## Evidence at a glance

| Verified experiment | Selected model | Holdout AP | ROC-AUC | Brier |
|---|---|---:|---:|---:|
| NYC 311, bounded 2025 sample, 30-day horizon | Logistic Regression | 0.5730 | 0.6803 | 0.2259 |
| USGS 2024 catalogue, 14-day horizon | Random Forest | 0.3243 | 0.7483 | 0.0878 |

The USGS prior baseline AP was 0.1110 (selected-model AP is approximately 2.92 times the prior baseline AP). The experiments concern recorded-event recurrence, not severity, seismic hazard or earthquake forecasting. The two domains are not directly comparable. See [verified results and caveats](docs/results.md).

Phase 10's reference checks passed 181 tests, achieved 82% combined statement/branch coverage, and exercised all ten dashboard workspaces in Chromium. The dependency audit reported no known vulnerabilities in that scanned environment; it is not a security certification. Live Gemini remains unverified without an API key in CI.

## Architecture

```mermaid
flowchart LR
    A["Dataset profile + source"] --> B["Normalize and audit"]
    B --> C["Projected cell-day history"]
    C --> D["Historical features and future labels"]
    D --> E["Purged CV, tuning, calibration"]
    E --> F["Versioned manifest + model reports"]
    F --> G["FastAPI services"]
    G --> H["Streamlit intelligence studio"]
    G --> I["Bounded evidence inventory"]
    I --> J["Gemini fact-ID selection"]
    J --> K["Validated facts / fallback"]
    K --> H
```

[Architecture and data flow](docs/architecture.md) · [ML methodology](docs/methodology.md) · [Model card](docs/model-card.md)

## What it does

- Acquires NYC 311, Chicago 311 or a bounded USGS catalogue; accepts custom CSV and Point GeoJSON using explicit dataset profiles.
- Builds historical cell and neighbour features; predicts whether at least one event will be recorded in the subsequent target window.
- Compares Logistic Regression, Random Forest, Histogram Gradient Boosting and XGBoost using purged chronological CV, Optuna tuning, calibration and holdout diagnostics.
- Supports Isolation Forest anomaly scores, DBSCAN point clustering, permutation importance and approximate probability-space SHAP.
- Serves dataset-aware coordinate and feature predictions, cached artifacts, spatial risk maps, source metadata and an evidence-grounded analyst.
- Offers ten dashboard workspaces with interactive maps, exports, model diagnostics and a dark glassmorphism theme.

## Run locally

Python 3.11 is recommended. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip "setuptools>=84.1.0"
python -m pip install -e ".[dev]"
```

Copy `.env.example` to `.env` as a reference and export non-default environment variables before starting each process; configure optional provider keys securely. Train a model before starting inference. For example, acquire the same fixed USGS catalogue scope:

```bash
python scripts/train.py --dataset usgs_socal --start 2024-01-01 --end 2025-01-01 --full --cell-size-m 20000 --horizon-days 14 --tune --trials 2
```

Alternatively, use an existing trusted source CSV and acquisition manifest, following the [reproduction guide](docs/reproduce.md).

Start the API and dashboard in separate terminals:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```bash
streamlit run dashboard/app.py
```

Open http://localhost:8501 and select the trained dataset. API documentation: http://127.0.0.1:8000/docs. See [quickstart and troubleshooting](docs/quickstart.md).

## Dashboard walkthrough

Ten dedicated workspaces: Overview, Dataset Explorer, Spatial Intelligence, Hotspot Detection, Risk Prediction, Anomaly Detection, Temporal Analytics, Model Lab, Explainable AI and AI Analyst.

[Actual browser screenshot archive and demo sequence](docs/demo.md) · [Dashboard reference](docs/dashboard.md)

## Quality and reproducibility

```bash
ruff check geopulse backend dashboard scripts
python -m coverage run -m pytest
python -m coverage report --fail-under=80
python scripts/check_docs.py
```

- [Post-merge Phase 10 CI](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403605461)
- [Real-data retraining, API, concurrency and browser regression](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403140213)
- [Security audit](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403605151)

## Documentation

| Guide | Purpose |
|---|---|
| [Quickstart](docs/quickstart.md) | Clean installation, training and first prediction |
| [Architecture](docs/architecture.md) | Component boundaries and data flow |
| [Datasets](docs/datasets.md) | Source profiles, sampling and limitations |
| [Methodology](docs/methodology.md) | Target, features, validation and evaluation |
| [Results](docs/results.md) | Verified benchmarks and historical comparisons |
| [Model card](docs/model-card.md) | Intended use and evaluation boundaries |
| [Reproduction](docs/reproduce.md) | Artifact provenance and reproducible experiments |
| [API](docs/api.md) | Endpoint contracts |
| [GenAI](docs/genai.md) | Evidence selection, safeguards and failure states |
| [Dashboard](docs/dashboard.md) | Workspaces and visualization semantics |
| [Demo](docs/demo.md) | Browser previews and walkthrough |
| [Quality](docs/quality.md) | Tests, security and publication recovery |
| [Deployment](docs/deployment.md) | Existing hosting setup and release prerequisites |
| [Placement](docs/placement.md) | Evidence-backed resume wording and interview preparation |
| [Release checklist](docs/release-checklist.md) | Outstanding validation and deployment gates |

## Scope and limitations

NYC data is sampled; zero recorded events are not proof that no real events occurred. Chicago's upstream acquisition returned HTTP 503; adapter support is tested but no real Chicago benchmark is claimed. USGS is a historical portability experiment, not an earthquake forecast. Live Gemini connectivity still requires separate verification. No authentication, distributed rate limiting, formal penetration test or production load certification is claimed. Production deployment of the redesigned development version is deferred until the release phase.

The project has no marketing website, accounts, subscriptions or unrelated CRUD features. See [quality and release limitations](docs/quality.md).
