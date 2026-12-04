"""Application composition; business logic lives in routes and services."""
import logging
import os
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.core import _dataset, _dataset_ids
from backend.routes import analyst, analytics, catalog, models, spatial

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("geopulse.api")


def create_app():
    app = FastAPI(title="GeoPulse AI API", version="0.7.0",
                  description="Dataset-aware geospatial event recurrence analytics")
    app.middleware("http")(request_logging)
    for module in (catalog, models, analytics, spatial, analyst):
        app.include_router(module.router)
    return app


async def request_logging(request: Request, call_next):
    started = time.perf_counter()
    dataset_id = request.query_params.get("dataset", "nyc311")
    if dataset_id not in _dataset_ids():
        return JSONResponse(status_code=404, content={"detail": "Unknown dataset"})
    token = _dataset.set(dataset_id)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed method=%s path=%s", request.method, request.url.path)
        raise
    finally:
        _dataset.reset(token)
    logger.info(
        "request_complete method=%s path=%s status=%s duration_ms=%.1f",
        request.method, request.url.path, response.status_code,
        (time.perf_counter() - started) * 1000,
    )
    return response



app = create_app()
