"""Verify additional browser interactions using the real local API, not mocked UI data."""
import csv
import json
import os
from pathlib import Path

import requests
from playwright.sync_api import expect, sync_playwright

DATASET = os.getenv("GEOPULSE_BROWSER_DATASET", "usgs_socal")
HORIZON = 30 if DATASET == "nyc311" else 14
OUT = Path("dashboard-preview") / DATASET
OUT.mkdir(parents=True, exist_ok=True)


def api(route, **params):
    response = requests.get(f"http://127.0.0.1:8000/api/{route}",
                            params={"dataset": DATASET, **params}, timeout=60)
    response.raise_for_status()
    return response.json()


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        page.set_default_timeout(45000)
        page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
        sidebar = page.get_by_test_id("stSidebar")
        expect(sidebar.get_by_text("GEOSPATIAL INTELLIGENCE STUDIO")).to_be_visible()
        if DATASET != "nyc311":
            sidebar.get_by_role("combobox").click()
            page.get_by_role("option", name=DATASET.replace("_", " ").upper(), exact=True).click()

        def settled():
            expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning", timeout=120000)
            expect(page.get_by_test_id("stException")).to_have_count(0)

        def visit(name, title):
            sidebar.get_by_text(name, exact=True).click()
            expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()
            settled()

        def choose(label, option):
            page.get_by_test_id("stSelectbox").filter(has_text=label).get_by_role("combobox").click()
            page.get_by_role("option", name=option, exact=True).click()

        def download(label, filename):
            expect(page.get_by_role("button", name=label, exact=True)).to_be_visible()
            settled()
            with page.expect_download() as event:
                page.get_by_role("button", name=label, exact=True).click()
            result = event.value
            assert result.suggested_filename == filename
            target = OUT / filename
            result.save_as(target)
            return target

        visit("Dataset Explorer", "Understand your data")
        metadata = json.loads(download("Download dataset metadata", f"{DATASET}-metadata.json").read_text())
        assert metadata["dataset_id"] == DATASET
        print("INTERACTION_PASSED: metadata JSON download")

        visit("Spatial Intelligence", "Recurrence risk map")
        known = api("risks", limit=1)["cells"][0]
        band = known["risk_level"]
        choose("Risk band", band)
        expected = api("risks", risk_level=band, limit=3000)["cells"]
        expect(page.get_by_test_id("stMetric").filter(has_text="Displayed cells")).to_contain_text(f"{len(expected):,}")
        rows = list(csv.DictReader(download("Download displayed risk cells", f"{DATASET}-risk-cells.csv").open()))
        assert len(rows) == len(expected) and all(row["risk_level"] == band for row in rows)
        print("INTERACTION_PASSED: risk filter and matching CSV export")

        visit("Risk Prediction", "Estimate recurrence")
        page.get_by_text("Engineered features", exact=True).click()
        page.get_by_role("button", name="Estimate recurrence risk", exact=True).click()
        expect(page.get_by_text(f"{HORIZON}-day recurrence", exact=True)).to_be_visible(timeout=120000)
        expect(page.get_by_test_id("stPlotlyChart").first).to_be_visible()
        print("INTERACTION_PASSED: manual prediction and local SHAP")

        visit("Temporal Analytics", "Understand recorded activity")
        choose("Aggregation", "Monthly")
        expect(page.get_by_test_id("stPlotlyChart").first).to_be_visible()
        history = list(csv.DictReader(download("Download selected history", f"{DATASET}-history.csv").open()))
        assert sum(int(row["complaint_count"]) for row in history) == sum(row["complaint_count"] for row in api("analytics/trends")["daily"])
        print("INTERACTION_PASSED: monthly aggregation and daily history export")

        visit("Anomaly Detection", "Investigate unusual activity")
        page.get_by_text("Show flagged cells only", exact=True).click()
        expected = api("anomalies")["flagged_cells"]
        if expected:
            label = f"Download flagged anomalies ({expected:,} rows)"
            rows = list(csv.DictReader(download(label, f"{DATASET}-flagged-anomalies.csv").open()))
            assert len(rows) == expected and all(row["is_anomaly"] == "True" for row in rows), (len(rows), expected)
        else:
            expect(page.get_by_text("No cells exceed the reference threshold.")).to_be_visible()
        print("INTERACTION_PASSED: anomaly filter")

        visit("Hotspot Detection", "Discover spatial clusters")
        sample = api("features/sample")
        lon, lat = sample["longitude"], sample["latitude"]
        document = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [lon + i * .00001, lat]}}
            for i in range(10)
        ]}
        page.locator('input[type="file"]').set_input_files({
            "name": "points.geojson", "mimeType": "application/geo+json", "buffer": json.dumps(document).encode()
        })
        page.get_by_role("button", name="Run DBSCAN").click()
        expect(page.get_by_text("Noise points", exact=True)).to_be_visible()
        rows = list(csv.DictReader(download("Download clustered points", "clustered-points.csv").open()))
        assert len(rows) == 10 and all(int(row["cluster"]) >= 0 for row in rows)
        print("INTERACTION_PASSED: GeoJSON clustering and CSV export")

        visit("AI Analyst", "Ask GeoPulse")
        choose("Analysis topic", "Historical trends")
        page.get_by_role("button", name="Ask GeoPulse", exact=True).click()
        expect(page.get_by_text("Grounded response", exact=True)).to_be_visible(timeout=120000)
        expect(page.get_by_text("Local evidence fallback, not a Gemini-generated answer.", exact=False)).to_be_visible()
        expect(page.get_by_test_id("stException")).to_have_count(0)
        print("INTERACTION_PASSED: scoped analyst fallback")
        browser.close()


if __name__ == "__main__":
    main()
