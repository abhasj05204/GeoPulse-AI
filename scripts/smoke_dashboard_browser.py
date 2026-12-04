"""Headless browser smoke checks against a real, saved dataset; no deployment."""
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

DATASET = os.getenv("GEOPULSE_BROWSER_DATASET", "usgs_socal")
HORIZON = 30 if DATASET == "nyc311" else 14
OUT = Path("dashboard-preview") / DATASET
OUT.mkdir(parents=True, exist_ok=True)


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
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

        def visit(name, title, *, chart=False, screenshot=True):
            sidebar.get_by_text(name, exact=True).click()
            expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()
            if chart:
                expect(page.get_by_test_id("stPlotlyChart").first).to_be_visible()
            settled()
            if screenshot:
                page.screenshot(path=str(OUT / (name.lower().replace(" ", "-") + ".png")))
            print(f"BROWSER_WORKSPACE_PASSED: {name}")

        visit("Overview", "Geospatial intelligence", chart=True)
        expect(page.get_by_test_id("stMetric").filter(has_text="Recorded events").first).to_be_visible()
        visit("Dataset Explorer", "Understand your data")
        expect(page.get_by_text("Dataset definition", exact=True)).to_be_visible()
        visit("Spatial Intelligence", "Recurrence risk map", chart=True)
        page.get_by_test_id("stSelectbox").filter(has_text="Map layer").get_by_role("combobox").click()
        page.get_by_role("option", name="Probability-weighted density", exact=True).click()
        expect(page.get_by_test_id("stPlotlyChart").first.locator("canvas.maplibregl-canvas").first).to_be_visible()
        settled()
        page.screenshot(path=str(OUT / "risk-density.png"))
        visit("Hotspot Detection", "Discover spatial clusters", screenshot=False)
        page.locator('input[type="file"]').set_input_files({
            "name": "synthetic-points.csv", "mimeType": "text/csv",
            "buffer": (b"latitude,longitude\n40.7,-73.9\n40.7001,-73.9001\n40.7002,-73.9002\n"
                       if DATASET == "nyc311" else
                       b"latitude,longitude\n34.0,-117.0\n34.0001,-117.0001\n34.0002,-117.0002\n"),
        })
        expect(page.get_by_role("button", name="Run DBSCAN")).to_be_visible()
        page.get_by_role("button", name="Run DBSCAN").click()
        expect(page.get_by_text("Noise points", exact=True)).to_be_visible()
        expect(page.get_by_test_id("stPlotlyChart").first).to_be_visible()
        settled()
        page.screenshot(path=str(OUT / "hotspot-detection.png"))
        visit("Spatial Intelligence", "Recurrence risk map", chart=True, screenshot=False)
        page.get_by_role("button", name="Open cell prediction", exact=True).click()
        expect(page.get_by_role("heading", name="Estimate recurrence", exact=True)).to_be_visible()
        print("BROWSER_CELL_HANDOFF_PASSED")
        visit("Risk Prediction", "Estimate recurrence", screenshot=False)
        page.get_by_role("button", name="Estimate risk at coordinates").click()
        expect(page.get_by_text(f"{HORIZON}-day recurrence", exact=True)).to_be_visible(timeout=120000)
        expect(page.get_by_test_id("stPlotlyChart").first).to_be_visible()
        settled()
        page.screenshot(path=str(OUT / "risk-prediction.png"))
        visit("Anomaly Detection", "Investigate unusual activity", chart=True)
        visit("Temporal Analytics", "Understand recorded activity", chart=True)
        visit("Model Lab", "Evaluate the models", chart=True)
        expect(page.get_by_text("Holdout diagnostics", exact=True)).to_be_visible()
        visit("Explainable AI", "Understand model behavior", chart=True)
        visit("AI Analyst", "Ask GeoPulse", screenshot=False)
        page.get_by_role("button", name="Ask GeoPulse", exact=True).click()
        expect(page.get_by_text("Local evidence fallback, not a Gemini-generated answer.", exact=False)).to_be_visible(timeout=120000)
        expect(page.get_by_text("Grounded response", exact=True)).to_be_visible()
        settled()
        page.screenshot(path=str(OUT / "ai-analyst.png"))
        expect(page.get_by_test_id("stException")).to_have_count(0)

        visit("Overview", "Geospatial intelligence", chart=True, screenshot=False)
        page.set_viewport_size({"width": 390, "height": 844})
        # The auto sidebar state collapses on a narrow viewport; wait for its transition.
        page.wait_for_function("""() => {
            const el = document.querySelector(\'[data-testid="stSidebar"]\');
            return !el || el.getBoundingClientRect().right <= 2 || getComputedStyle(el).visibility === "hidden";
        }""")
        heading = page.get_by_role("heading", name="Geospatial intelligence", exact=True)
        expect(heading).to_be_visible()
        heading.scroll_into_view_if_needed()
        page.screenshot(path=str(OUT / "overview-mobile.png"))
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 4")
        print("BROWSER_MOBILE_LAYOUT_PASSED")
        browser.close()


if __name__ == "__main__":
    main()
