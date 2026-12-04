# GeoPulse dashboard

The dashboard is a Streamlit research workspace backed by the dataset-aware FastAPI service. The UI presents historical model outputs rather than a live operational monitoring or hazard system.

## Start locally

Train at least one dataset or restore its matching trusted model/processed-data artifacts. From the repository root, install the project and run the two services in separate terminals:

```bash
pip install -e .
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```bash
streamlit run dashboard/app.py
```

The dashboard uses `GEOPULSE_API_URL` (default http://127.0.0.1:8000). Select a dataset with trained artifacts in the sidebar. The dataset catalog, API connection and model-availability state remain visible even when an analytical source is missing. Refresh data reruns the current workspace; there is no cross-session analytical response cache.

## Workspaces

| Workspace | Main inputs | Output |
|---|---|---|
| Overview | Dataset | Observed event count, known spatial cells, labelled rows, activity chart, selected holdout metrics |
| Dataset Explorer | Dataset | Source audit, native event definition, CRS, timezone, cell size, horizon, coverage, JSON export |
| Spatial Intelligence | Risk band, map layer, basemap, display limit | MapLibre known-cell map, probability-weighted density, cell table, CSV export and handoff to prediction |
| Hotspot Detection | Point CSV/GeoJSON, eps in metres, min_samples, projected CRS | Input audit, DBSCAN clusters and noise, map, CSV export |
| Risk Prediction | Known-cell coordinates or hypothetical engineered features | Recurrence probability, relative risk band, model name, historical target window, optional SHAP |
| Anomaly Detection | Flagged-only filter | Anomaly counts, map, scores and CSV export |
| Temporal Analytics | Inclusive date bounds, day/week/month aggregation | Recorded activity, peak count, reported-day count, period chart and daily CSV |
| Model Lab | Dataset | Development CV and holdout comparison, ROC, PR, reliability and confusion matrix |
| Explainable AI | Dataset | Global SHAP and holdout permutation importance |
| AI Analyst | Topic, question, optional dates/coordinates | Validated evidence selections, citations, abstention and labelled local fallback |

The active workspace is rendered on demand instead of running all analytical views on every interaction. Dataset-scoped requests merge query parameters without changing the selected dataset. Request reuse is limited to one dashboard rerun. The dashboard never sends uploaded raw records or model files to a training endpoint.

## Visual system

The UI uses a dark navy base, cyan/violet accents, translucent bordered panels, a shared Plotly theme, high-contrast risk labels, a flexible sidebar and responsive column styling. `dashboard/theme.py` centralizes the visual tokens; `dashboard/maps.py` creates MapLibre traces without API keys. The external basemap tiles require network access; numerical tables and CSV exports are available independently of tile rendering. Streamlit CSS selectors are version-sensitive, and browser checks should be repeated when upgrading Streamlit.

## Interpretation and data handling

- Risk band colors are accompanied by text labels. Relative recurrence probability is not absolute severity. Density maps aggregate displayed probabilities spatially and are not calibrated geographic probability surfaces.
- Risk display caps return the highest-probability matching cells first, not a representative sample. Open a known cell in Risk Prediction to use its actual grid-centre coordinates.
- Temporal groups can include partial weeks or months. Missing dates are not imputed. Labelled panels are explicitly distinguished from observed history.
- Local uploaded files are capped at 5 MiB. Only valid WGS84 latitude/longitude coordinates are passed to DBSCAN, with at most the first 10,000 valid points retained and omissions shown. Non-point geometries are rejected. Do not upload confidential location records. This is exploratory clustering, not training or a dataset-import workflow.
- SHAP is approximate attribution, not causal evidence. Editing engineered features creates a hypothetical scenario, not an observed location.
- Gemini answers use source evidence; fallback is clearly labelled. USGS data remains a historical catalogue experiment, not an earthquake forecast.

## Verification

Run `pytest` for dashboard helper, navigation and API regression tests. The browser workflow `.github/workflows/dashboard-browser.yml` restores the verified Phase 6 USGS artifact, starts local services, uses headless Chromium to exercise workspaces and captures desktop/mobile PNG previews in a GitHub Actions artifact. No deployment occurs. Browser layout checks are smoke tests rather than exhaustive visual or accessibility audits.
