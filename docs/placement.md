# Placement and interview preparation

Use these as evidence-backed talking points. Adapt wording to your actual contribution and understanding; do not claim independent authorship of work you did not personally do. The project was developed with AI assistance. Be prepared to explain, reproduce and modify the code yourself.

## Resume-ready options

**GeoPulse AI | Geospatial ML and Explainable Analytics**  
Python, scikit-learn, XGBoost, Optuna, SHAP, FastAPI, Streamlit, Gemini, GitHub Actions

- Developed a dataset-aware geospatial ML pipeline for recorded-event recurrence using projected grid cells, historical lag features, purged temporal cross-validation and probability calibration.
- Benchmarked four classifiers; documented NYC 311 holdout AP of 0.573 and USGS catalogue holdout AP of 0.324 versus a 0.111 prior baseline in separate historical experiments.
- Integrated coordinate-based inference, Isolation Forest, DBSCAN, SHAP explanations and evidence-grounded AI in a ten-workspace analytical dashboard.
- Implemented artifact integrity checks and CI quality gates; the Phase 10 reference passed 181 automated tests with 82% combined statement/branch coverage.

For a two-bullet resume, prioritize the first and third bullets and include the verified benchmark most relevant to the role. Avoid phrasing such as "92% accurate", "earthquake prediction", "production-scale", "hallucination-free", or "AI agent" because the evidence does not establish those claims.

## 30-second pitch

GeoPulse AI is a geospatial ML research project that turns timestamped location records into cell-level recurrence estimates. Instead of randomly splitting observations, the pipeline uses purged chronological validation and dataset-specific models. A FastAPI layer serves probabilities and SHAP explanations, while a Streamlit dashboard presents interactive risk maps and a constrained Gemini evidence selector. The project was verified using historical NYC 311 and USGS datasets, with reproducible CI artifacts and explicit limitations.

## Interview questions

| Question | Strong technical answer |
|---|---|
| Why this problem? | Recorded service-request recurrence can expose patterns for exploratory prioritization. Recurrence is not physical severity; reporting bias matters. |
| What is the target? | A binary indicator of at least one recorded event in the next horizon days for an eligible known cell. Features exclude the feature date; labels use subsequent days. |
| Why a projected CRS? | A metre-based grid avoids treating degrees as constant physical distance. Profiles define projection, bounds and timezone. |
| How did you prevent leakage? | Historical features only use past records. Cell eligibility is prospective, dates are grouped, and labels whose future window reaches evaluation are purged. |
| Why average precision? | Positive recurrence is imbalanced; AP summarizes precision-recall ranking. Report ROC-AUC and calibration as complementary metrics, and compare the prior and frequency baselines. |
| Why not select highest holdout AP? | That would tune on the test set. Select by development CV; use holdout for evaluation. Reused holdouts are development comparisons, not external tests. |
| Did calibration improve the model? | Not necessarily. NYC Brier worsened from 0.2188 to 0.2259; USGS selected-model Brier was 0.0878 versus 0.0998 prior baseline. Report both raw and calibrated metrics. |
| What makes it multi-dataset? | Reuse the schema normalization, grid-feature and validation pipeline; independently fit every dataset's model, calibration and reference artifacts. |
| Isolation Forest versus DBSCAN? | Isolation Forest flags unusual feature vectors relative to a development reference; DBSCAN clusters uploaded point density and identifies noise. Neither provides labelled anomaly accuracy. |
| How does SHAP work here? | Bounded permutation SHAP approximates feature contributions to the final calibrated probability relative to development reference rows. It explains model behavior, not causation. |
| Why use Gemini? | For natural-language evidence selection. It chooses existing fact IDs; server validates and renders factual text. No raw generated numerical claims are accepted. |
| What if Gemini fails? | Return clearly labelled local evidence or insufficiency; do not fabricate answers. Live provider connectivity remains unverified without a key. |
| How are artifacts protected? | Stage training, publish a manifest last, check file hashes and generation, and reject incomplete bundles. Joblib still requires trusted storage. |
| How does the API handle scale? | Bounded per-process caches, request limits, separate services and a local concurrent smoke test. Production load and distributed limits remain unverified. |
| What would you improve next? | Later unseen time-period validation, sampling bias mitigation, independent domain review, persistent artifacts, deployment controls and live provider checks. |

## Hands-on preparation

Before an interview, run the project locally, trace a sample coordinate through projection and grid indexing, explain a purged fold with dates, inspect the evaluation report, and demonstrate a real SHAP result. Practice changing one filter or adding a small test without relying on generated code. Use [demo](demo.md), [methodology](methodology.md), [model card](model-card.md) and [results](results.md) as references.
