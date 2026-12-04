"""Bounded local API concurrency smoke test, not a production capacity benchmark."""
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter

from fastapi.testclient import TestClient

from backend.main import app


def main():
    client = TestClient(app)
    params = {"dataset": "usgs_socal"}
    sample = client.get("/api/features/sample", params=params)
    assert sample.status_code == 200
    features = sample.json()["features"]
    expected = client.post("/api/predict", params=params, json={"features": features}).json()

    def request(index):
        start = perf_counter()
        if index % 4 == 0:
            response = client.get("/api/health")
            assert response.json()["dataset_id"] == "nyc311"
        else:
            response = client.post("/api/predict", params=params, json={"features": features})
            assert response.json() == expected
        assert response.status_code == 200
        return (perf_counter() - start) * 1000, response.headers["X-Request-ID"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(request, range(40)))
    elapsed = sorted(item[0] for item in results)
    assert len({item[1] for item in results}) == 40
    print(f"CONCURRENT_API_PASSED: 40 requests, 4 workers, median={median(elapsed):.2f}ms, p95={elapsed[37]:.2f}ms")


if __name__ == "__main__":
    main()
