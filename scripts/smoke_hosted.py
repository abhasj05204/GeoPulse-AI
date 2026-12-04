"""Verify the hosted release without retraining or changing production data."""
import os
import time

import requests
from playwright.sync_api import expect, sync_playwright

API = "https://geopulse-api-hpjz.onrender.com"
DASHBOARD = "https://geopulse-dashboard-u90n.onrender.com"
EXPECTED_COMMIT = os.getenv("GEOPULSE_EXPECTED_COMMIT", "")


def get(route, dataset="nyc311", **params):
    response = requests.get(f"{API}/api/{route}", params={"dataset": dataset, **params}, timeout=90)
    response.raise_for_status()
    assert response.headers["X-Request-ID"]
    return response.json()


def post(route, dataset, payload):
    response = requests.post(f"{API}/api/{route}", params={"dataset": dataset}, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def wait_for_release():
    # Allow for Render's asynchronous builds and free-service cold starts.
    deadline = time.monotonic() + 720
    while time.monotonic() < deadline:
        try:
            release = get("release")
            if EXPECTED_COMMIT and release["commit"] != EXPECTED_COMMIT:
                raise ValueError("Hosted commit is not the expected release")
            for dataset in ("nyc311", "usgs_socal"):
                assert get("ready", dataset)["status"] == "ready"
            response = requests.get(f"{DASHBOARD}/_stcore/health", timeout=90)
            response.raise_for_status()
            print("HOSTED_RELEASE_READY:", release)
            return
        except (requests.RequestException, ValueError, KeyError, AssertionError) as exc:
            print("Waiting for release:", type(exc).__name__, flush=True)
            time.sleep(10)
    raise RuntimeError("Hosted release did not become ready within the smoke-test window")


def main():
    expect.set_options(timeout=120000)
    wait_for_release()
    catalog = {item["dataset_id"]: item for item in get("datasets")["datasets"]}
    for dataset in ("nyc311", "usgs_socal"):
        assert catalog[dataset]["model_available"]
        for route in ("datasets/metadata", "performance", "analytics/summary", "analytics/trends",
                      "risks", "anomalies", "explain/shap", "evaluation/curves"):
            get(route, dataset)
        sample = get("features/sample", dataset)
        manual = post("predict", dataset, {"features": sample["features"]})
        location = post("predict/location", dataset, {"latitude": sample["latitude"],
                        "longitude": sample["longitude"], "include_explanation": True})
        assert abs(manual["recurrence_probability"] - location["prediction"]["recurrence_probability"]) < 1e-10
        assert location["explanation"]["additivity_error"] < 1e-6
        print("HOSTED_DATASET_PASSED:", dataset, flush=True)
    status = get("ai/status")
    answer = post("ai/ask", "nyc311", {"question": "How did the selected model perform?", "topic": "model"})
    assert answer["citations"], answer["status"]
    if status["configured"]:
        print("HOSTED_GEMINI_RESULT:", answer["status"], answer.get("provider_error"), flush=True)
    else:
        assert answer["status"] == "fallback"
        print("HOSTED_GEMINI_NOT_CONFIGURED: verified evidence fallback", flush=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.set_default_timeout(120000)
        page.goto(DASHBOARD, wait_until="domcontentloaded", timeout=120000)
        # Public Streamlit initialization can take longer than Playwright's default assertion timeout.
        sidebar = page.get_by_test_id("stSidebar")
        expect(sidebar.get_by_text("GEOSPATIAL INTELLIGENCE STUDIO")).to_be_visible()
        pages = [
            ("Overview", "Geospatial intelligence", True),
            ("Dataset Explorer", "Understand your data", False),
            ("Spatial Intelligence", "Recurrence risk map", True),
            ("Hotspot Detection", "Discover spatial clusters", False),
            ("Risk Prediction", "Estimate recurrence", False),
            ("Anomaly Detection", "Investigate unusual activity", True),
            ("Temporal Analytics", "Understand recorded activity", True),
            ("Model Lab", "Evaluate the models", True),
            ("Explainable AI", "Understand model behavior", True),
            ("AI Analyst", "Ask GeoPulse", False),
        ]
        from pathlib import Path
        output = Path("hosted-preview")
        output.mkdir(exist_ok=True)
        for dataset in ("nyc311", "usgs_socal"):
            if dataset != "nyc311":
                sidebar.get_by_role("combobox").click()
                page.get_by_role("option", name="USGS SOCAL", exact=True).click()
            for name, title, chart in pages:
                sidebar.get_by_text(name, exact=True).click()
                expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()
                expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
                expect(page.get_by_test_id("stException")).to_have_count(0)
                if chart:
                    expect(page.get_by_test_id("stPlotlyChart").first).to_be_visible()
                if name == "Risk Prediction":
                    page.get_by_role("button", name="Estimate risk at coordinates").click()
                    horizon = 30 if dataset == "nyc311" else 14
                    expect(page.get_by_text(f"{horizon}-day recurrence", exact=True)).to_be_visible()
                    expect(page.get_by_test_id("stPlotlyChart").first).to_be_visible()
                    expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
                page.screenshot(path=str(output / f"{dataset}-{name.lower().replace(' ', '-')}.png"))
                print("HOSTED_WORKSPACE_PASSED:", dataset, name, flush=True)
        browser.close()


if __name__ == "__main__":
    main()
