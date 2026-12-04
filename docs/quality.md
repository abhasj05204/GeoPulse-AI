# Quality assurance and release checks

Phase 10 verifies the development branch without deploying it. Use a clean Python 3.11 environment and install development dependencies:

```bash
python -m pip install --upgrade pip "setuptools>=84.1.0"
python -m pip install -e ".[dev]"
ruff check geopulse backend dashboard scripts
python -m coverage run -m pytest
python -m coverage report --fail-under=80
python -m coverage xml
```

The coverage gate combines statement and branch coverage across the application packages; it is not a guarantee of correctness or exhaustive UI coverage. CI checks the application modules, compileability, startup shell syntax, regression suite and coverage. Obsolete overlapping runs for the same ref are cancelled.

## Release regression

The real-dataset release regression workflow restores the previously acquired public USGS source and retrains the model using the current CLI. It verifies the dataset bundle, exact-cell inference, SHAP additivity, grounded evidence, concurrent request isolation, all ten dashboard workspaces and a 390-pixel mobile viewport. It publishes the newly trained artifacts and browser previews for review. The analyst uses mocked provider selections unless an existing Actions Gemini secret permits a separate live request. No production service is changed. The concurrency check uses 40 requests across four local TestClient threads; it measures a local smoke workload, not deployed throughput or capacity.

The security audit workflow records resolved dependencies, runs pip check and pip-audit, and scans application code with Bandit at medium-or-higher severity and confidence. Advisory results can change; rerun before a release. Passing scans do not certify absence of vulnerabilities.

## Publication safety

CLI training writes model and processed artifacts into a temporary staging directory. Successful training creates a manifest with the dataset ID, generation ID, SHA-256 file digests and key library versions. The publisher exclusively creates a .publishing marker and replaces individual files before publishing the manifest last. The API refuses dependent requests while publication is incomplete or when verified files do not match the manifest; it rejects responses spanning a detected publication change. Historical bundles without a manifest remain readable for compatibility, but do not have the new full-bundle integrity guarantee.

This is fail-closed publication, not an atomic multi-file filesystem transaction. If a publication fails, stop serving and make sure no publisher is running, restore a known-good coherent bundle or remove the marker and rerun training while offline. Do not remove the marker and serve partial files. Hashes detect corruption or mismatched files; they are not signatures or protection against a malicious storage writer. Only load trusted, server-generated joblib artifacts. Library versions are recorded for reproducibility, not a guarantee of binary compatibility.

## AI provider limits

The default process-local rolling Gemini budgets are 10 attempts per minute and 100 attempts per 24 hours; configure GEMINI_REQUESTS_PER_MINUTE and GEMINI_REQUESTS_PER_DAY. Zero disables paid attempts. Failed provider calls still consume the attempt budget. Limits reset on process restart and are independent across workers; provider-side quotas, billing controls and an external rate limiter remain necessary for a public multi-worker deployment. Missing credentials and exhausted budgets use labelled evidence fallback.

## Remaining release limitations

- A live Gemini request is not verified without the Actions secret.
- Chicago real-source training remains pending until its upstream service is available.
- The API remains a research portfolio service. No formal penetration test, exhaustive accessibility audit, production load test or distributed abuse protection is claimed.
- Browser basemap tiles require network access. The dashboard does not present USGS results as earthquake forecasts or safety advice.
