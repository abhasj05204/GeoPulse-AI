# Dataset source and handling

## NYC 311 Service Requests from 2020 to Present

Primary source: [NYC Open Data dataset erm2-nwe9](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9/data). The city describes it as a daily-updated set of service requests that can be directed to specific agencies. The source page currently lists 23.2 million rows and 44 columns; fields include unique key, created date, complaint type, latitude, and longitude. The city warns that expected values can change and category value lists are not exhaustive. Verify the live schema before each formal acquisition.

## Acquisition and provenance

The current downloader divides the requested record budget over calendar days. Within each nonempty day it queries the source count and uses a seeded random offset to select a contiguous block in stable timestamp/unique-key order. This improves daily coverage over the original earliest-record time-slice approach. For budgets smaller than the number of days, selected days are spread across the interval.

A bounded acquisition is still a clustered sample, not a census or a uniform random sample. It cannot establish that an unobserved cell/day has no complaints; do not treat historical sample-based metrics as full-population evidence. Daily budgets are not redistributed when a day has fewer records than requested.

For a complete geocoded acquisition over a bounded date range, use `python scripts/train.py --start 2025-01-01 --end 2025-02-01 --full`. This can be much larger than the default sample. It retrieves all returned geocoded source records using pagination; source updates during acquisition can affect offset-based pagination, so prefer a fixed historical interval and retain the exact raw file. Rows without coordinates are excluded at the source. Keep a sufficiently long observation period for model training.

Use `--seed` to reproduce the sampling offsets for an unchanged source. Each download writes a sibling `.manifest.json` containing the source URL, date window, UTC acquisition time, seed, per-day counts and offsets, row totals and SHA-256 fingerprint. The raw CSV is the reproducible snapshot; the live source can change.

The recorded January–June 2025 experiment predates this acquisition change. Its metrics have not been recomputed.

## Infrastructure cohort

The default modelling cohort includes `Street Condition`, `Street Light Condition`, `Sidewalk Condition`, `Sewer`, `Water System`, `Highway Condition`, `Traffic Signal Condition`, and `Water Leak`. These are exact source complaint-type labels matched case-insensitively. They are configurable through `GEOPULSE_INFRA_TYPES` or `--complaint-types`. Run `python scripts/inspect_data.py data/raw/nyc311.csv` first and verify actual category values. If none match, training stops rather than silently using all 311 categories.

## Data handling

A Socrata application token is optional for small exploratory downloads but recommended for larger acquisitions. Set `SOCRATA_APP_TOKEN` locally. Raw and processed datasets are excluded from Git. Both inspection and training generate a source audit with row counts, invalid timestamps, invalid coordinates, blank categories, duplicates, missing identifiers, date coverage, and top complaint categories. Invalid field counts may overlap; the total invalid row count is deduplicated. Coverage is measured before filtering. The audit verifies the acquisition fingerprint when a manifest is present and includes the actual training cohort and configuration. Ambiguous and nonexistent local daylight-saving timestamps are rejected; explicit timezone offsets are converted to UTC.

## Spatial context

NYC grid coordinates use EPSG:32618 by default. Choose `--crs` for a suitable metre-based projection and optionally `--bounds WEST SOUTH EAST NORTH` to enforce a rectangular study area. The grid rejects coordinates outside the CRS area of use or supplied bounds. Hotspot clustering uses haversine distances by default and supports an optional projected CRS. OpenStreetMap enrichment is not yet implemented; any future use must follow ODbL attribution and the selected service's fair-use policy.


## Second real-world dataset: Chicago 311

Official source: [Chicago Data Portal, 311 Service Requests](https://data.cityofchicago.org/Service-Requests/311-Service-Requests/v6vf-nfxy/about_data), Socrata ID `v6vf-nfxy`. The current system began in December 2018; some legacy records are included. The source warns that information-only requests can be geocoded to the 311 center; the street-infrastructure cohort excludes those categories.

The Chicago profile maps native `sr_number` and `sr_type` to the canonical identifier and category; it uses America/Chicago time, UTM zone 16N (EPSG:32616) and a rectangular Chicago study-area guard. The default category allowlist is Pothole in Street Complaint, Street Light Out Complaint, Alley Light Out Complaint and Street Light All Out Complaint. The source audit records categories actually present in the selected cohort. A model predicts another recorded event in the selected cohort, not pothole severity or an engineering inspection outcome.

```bash
python scripts/train.py --dataset chicago311 --start 2025-01-01 --end 2025-10-01 --limit 45000 --cell-size-m 1000 --horizon-days 30 --tune --trials 3
```

This independently fits Chicago models; it does not apply the NYC model to Chicago. The same leakage-aware feature and evaluation contract is used. Sampled event coverage, selection bias and temporal/spatial dependencies remain limitations. `CHICAGO_SOCRATA_APP_TOKEN` is optional.

## Custom event datasets

Use [the example JSON profile](../configs/indore.example.json) as a template, not as evidence of actual Indore data. Provide a timestamp, event category, WGS84 latitude/longitude and optional stable event ID. The mapping is canonical name -> native column name. For GeoJSON use a FeatureCollection of Points, longitude then latitude, with event timestamp and category in properties. Null geometries are counted as invalid rows; non-Point geometries are rejected. Non-WGS84 source coordinates must be transformed before ingestion. Set the appropriate IANA timezone and projected metre-based CRS. A nonempty event name defines what the recurrence target means. The example is illustrative, not a real dataset.

```bash
python scripts/inspect_data.py my-events.csv --dataset indore --dataset-config configs/indore.example.json
python scripts/train.py --input my-events.csv --dataset indore --dataset-config configs/indore.example.json --cell-size-m 1000 --horizon-days 30
```

Custom profile IDs must be lowercase safe path components. Built-in IDs cannot be overridden through custom JSON. No category allowlist means all valid event categories are used. Training requires sufficient chronological history and both target classes after horizon purging; arbitrary static geospatial files are not recurrence datasets. Local input observation coverage defaults to its valid event date range unless a matching acquisition manifest is present. For a known wider local-file coverage period, specify both `--observation-start YYYY-MM-DD` and `--observation-end YYYY-MM-DD` (inclusive local dates). The range must include all valid source events and cannot contradict an acquisition manifest. Only assert coverage you can substantiate.

NYC retains its legacy output locations. Other datasets write to `data/raw/<dataset>/`, `data/processed/<dataset>/`, and `artifacts/<dataset>/`. The metadata records the actual event categories, dataset ID, source hash, CRS, timezone, observation period and snapshot hash. Each dataset must be trained separately. The API accepts a dataset query parameter and never falls back to another dataset's model or reports.

## Independent non-civic dataset: USGS earthquake catalogue

Source: [USGS FDSN Event Web Service](https://earthquake.usgs.gov/fdsnws/event/1/). The built-in `usgs_socal` profile uses UTC origin times, native `time`, `id`, `type`, `latitude`, `longitude` and `mag` fields, WGS84 coordinates and projected EPSG:32611. The fixed rectangle is west -119.99, south 32.0, east -114.01, north 37.0. Only recorded earthquakes of catalogue magnitude >= 2.0 are in the experiment; the source query uses 90-day windows and enforces half-open dates to prevent boundary duplication. It retains all returned records in the fixed query scope rather than sampling days. The source may be incomplete or revised, and magnitude and event detection depend on catalogue coverage.

```bash
python scripts/train.py --dataset usgs_socal --start 2024-01-01 --end 2025-01-01 --full --cell-size-m 20000 --horizon-days 14 --tune --trials 2
```

The target is another **catalogued** event in a previously observed 20 km grid cell during the subsequent 14-day label window, not the physical occurrence of all earthquakes, magnitude, damage or seismic hazard. This retrospective statistical experiment is not an earthquake forecast, early-warning or safety decision system. Magnitude is used for cohort selection, not as a future predictor. The independent model is not a scientific seismological model. Local input using the built-in profile must satisfy its magnitude and category contract.

The first Chicago acquisition workflow failed with HTTP 503 after retries; its connector is implemented and regression-tested but no Chicago real-data model metrics are available. The USGS workflow is an additional independent portability experiment rather than a replacement claim for Chicago validation.
