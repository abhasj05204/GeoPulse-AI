# Dashboard demo and screenshot evidence

## Actual screenshots

The following archive was captured by Chromium against a locally running FastAPI and Streamlit application using a freshly retrained real USGS catalogue model.

- [Phase 10 release-regression screenshot and model archive](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403140213/artifacts/15879625399)
- [Browser test run with all ten workspaces and mobile checks](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403140213)
- [Earlier standalone dashboard browser run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47400184361)

Open the archive's dashboard-preview directory for PNGs, including overview.png, overview-mobile.png, risk-prediction.png, model-lab.png and ai-analyst.png. These are actual application screenshots, not generated design mockups. Artifacts may expire; rerun the documented browser workflow to regenerate them. No current public deployment of the redesigned dashboard is asserted.

## Suggested five-minute presentation

| Time | Workspace | What to demonstrate |
|---|---|---|
| 0:00–0:40 | Overview / Dataset Explorer | Problem, recorded-event definition, observation window and dataset-specific model. |
| 0:40–1:25 | Spatial Intelligence | Filter known cells; distinguish risk bands from severity. |
| 1:25–2:10 | Risk Prediction | Open a known cell, show probability, target window and local SHAP. |
| 2:10–3:05 | Model Lab | Explain purged CV, prior baseline, AP and calibration. |
| 3:05–3:40 | Temporal Analytics / Anomaly Detection | Show historical counts and statistical flags, not confirmed incidents. |
| 3:40–4:25 | AI Analyst | Ask a scoped question; inspect cited facts and labelled fallback. |
| 4:25–5:00 | Repository / CI | Show reproducible evidence, test results and outstanding limitations. |

Use the civic NYC dataset for the primary story if it is trained locally. Use USGS to demonstrate independent portability, not earthquake forecasting. The uploaded-point DBSCAN workspace is an optional additional demo: use synthetic, non-confidential coordinates and explain that exploratory clustering does not train a model.

## Regenerate previews

Use the [quickstart](quickstart.md) to start local services. Install Playwright and its Chromium browser, restore/train the reference USGS dataset, then run `python scripts/smoke_dashboard_browser.py`. The script expects the dashboard at port 8501 and the USGS dataset ready through the local backend. It writes screenshots to dashboard-preview. See the [browser workflow](../.github/workflows/dashboard-browser.yml) for the CI environment.
