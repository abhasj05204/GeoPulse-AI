# Reproducing the reference experiments

## Evidence index

| Experiment | Workflow | Artifact |
|---|---|---|
| NYC corrected protocol (Phase 4) | [Run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47323650092) | [Input cohort and spatial artifacts](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47323650092/artifacts/15838396443) |
| NYC controlled comparison (Phase 5) | [Run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47386002164) | [Advanced model and reports](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47386002164/artifacts/15869276190) |
| USGS portability (Phase 6) | [Run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47388968760) | [Source and model bundle](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47388968760/artifacts/15868043316) |
| USGS fresh retraining (Phase 10) | [Run](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403140213) | [Release regression evidence](https://github.com/abhasj05204/GeoPulse-AI/actions/runs/47403140213/artifacts/15879625399) |

GitHub Actions artifacts can expire and may require signing in. The workflow logs and committed methodology remain available while their retention and repository settings permit. Do not claim that a link is a permanent dataset archive.

## Reproduce the USGS reference

1. Install the project as in [quickstart](quickstart.md).
2. Download and extract the Phase 6 artifact to a local directory named qa-reference. Keep the source CSV and acquisition manifest together. Verify the extracted files before running training.
3. Set GEOPULSE_STORAGE_DIR to a separate directory such as qa-bundle in your shell. For Bash: `export GEOPULSE_STORAGE_DIR=qa-bundle`. For PowerShell: `$env:GEOPULSE_STORAGE_DIR="qa-bundle"`.
4. Run:

```bash
python scripts/train.py --dataset usgs_socal --input qa-reference/data/raw/usgs_socal/usgs_socal.csv --cell-size-m 20000 --horizon-days 14 --tune --trials 2
python scripts/smoke_api.py
python scripts/smoke_analyst.py
python scripts/smoke_concurrency.py
```

These are the reference release regression commands. The provider test is optional; no configured key means it is explicitly skipped. The reference source SHA-256 is `c5ea5fae60bd4ed8d46a23a0a05a8d80956ec052dfb5fc9d26099fd3fc47ba38`.

Inspect qa-bundle/artifacts/usgs_socal/evaluation.json and bundle_manifest.json. Expected reference cohort counts: 1,486 recorded events, 30,162 development rows, 2,445 purged rows and 13,555 holdout rows. Floating-point metrics may vary with dependency versions or platform. The manifest records key package versions and hashes. The generated generation ID is intentionally different per publication.

## Reproduce the NYC comparisons

The corrected Phase 4 experiment is the source of the NYC metrics. Phase 5 reuses the saved Phase 4 panel and temporal cutoff. The advanced benchmark workflow documents the exact artifact restore and commands; inspect [.github/workflows/advanced-benchmark.yml](../.github/workflows/advanced-benchmark.yml) before running it. Do not pair a model with a mismatched panel or metadata. A fresh live download may change coverage and cannot be asserted identical to the archived cohort.

## Independent evaluation

To claim generalization, predefine a later unseen time period and/or spatial blocks, preserve the original development-only selection process, record the source and sampling protocol, and compare the selected model with both baseline methods. Report calibration and uncertainty; do not optimize on the test period.

[Methodology](methodology.md) · [Results](results.md) · [Model card](model-card.md)
