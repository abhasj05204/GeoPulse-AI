# Quickstart

## 1. Prepare an environment

Install Python 3.11 and Git. Clone the development branch explicitly:

```bash
git clone --branch develop https://github.com/abhasj05204/GeoPulse-AI.git
cd GeoPulse-AI
python -m venv .venv
```

Activate using `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. If PowerShell restricts scripts, use the virtual environment's Python executable directly instead of changing machine-wide policy.

```bash
python -m pip install --upgrade pip "setuptools>=84.1.0"
python -m pip install -e ".[dev]"
python -m pip check
```

Copy `.env.example` to `.env` using your editor or shell. Do not commit credentials. Optional Gemini configuration enables the analyst's provider; local fallback works without it. Export any non-default environment variables into the shell before starting training or either service. Storage configuration is evaluated at import time; simply editing .env is not sufficient for every entry point. For separate service processes, use the same storage location and set GEOPULSE_API_URL for Streamlit. Never paste secrets into command history; use a suitable local secret-loading method.

## 2. Train a dataset

For the primary civic-event use case, acquire a bounded sample (end date exclusive):

```bash
python scripts/train.py --dataset nyc311 --start 2025-01-01 --end 2025-10-01 --limit 45000 --cell-size-m 1000 --horizon-days 30
```

For the independent portability experiment:

```bash
python scripts/train.py --dataset usgs_socal --start 2024-01-01 --end 2025-01-01 --full --cell-size-m 20000 --horizon-days 14 --tune --trials 2
```

Use one or both commands. Live source availability and corrections can change results; use the [reproduction guide](reproduce.md) for the frozen reference source. Training takes compute and disk space, and the NYC panel can be large. Do not run training on every dashboard refresh. Models and data outputs are excluded from Git.

## 3. Start local services

In terminal A, with the environment activated:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In terminal B, activate the same environment:

```bash
streamlit run dashboard/app.py
```

Open http://localhost:8501. Select the trained dataset. If the API URL differs, set GEOPULSE_API_URL before starting Streamlit.

## 4. Verify the API

Open http://127.0.0.1:8000/docs for interactive Swagger. For USGS, the following commands use curl (curl.exe on Windows PowerShell):

```bash
curl "http://127.0.0.1:8000/api/health?dataset=usgs_socal"
curl "http://127.0.0.1:8000/api/ready?dataset=usgs_socal"
curl "http://127.0.0.1:8000/api/features/sample?dataset=usgs_socal"
```

For NYC replace the dataset parameter with nyc311. Copy latitude/longitude from the sample response into the dashboard Risk Prediction workspace, or into the /api/predict/location Swagger request body. This ensures you request an observed grid cell. Do not assume arbitrary coordinates are covered.

## 5. Run checks

```bash
ruff check geopulse backend dashboard scripts
python -m coverage run -m pytest
python -m coverage report --fail-under=80
```

## Troubleshooting

| Symptom | Action |
|---|---|
| Health works but readiness returns 503 | Train the selected dataset and check storage paths and coherent artifacts. |
| Dataset acquisition fails | Retry later or use an archived, trusted source with its manifest; do not silently substitute synthetic data for benchmark results. |
| Coordinate prediction returns 404 | Choose a known cell from the risk map or sample endpoint. |
| AI says local fallback | Check provider configuration, quota, budgets and network; fallback is expected without a key. |
| Publication incomplete | Follow the offline recovery procedure in [quality](quality.md). |
| Map tiles blank | Check internet access; tables and numerical predictions remain available. |
| Artifact cannot load after dependency upgrade | Recreate the environment matching its versions or retrain; do not load untrusted joblib. |
| Port occupied | Choose another port and update GEOPULSE_API_URL. |

See [API reference](api.md), [dashboard guide](dashboard.md) and [release checklist](release-checklist.md).
