"""Application composition; business logic lives in routes and services."""
import logging
import os
import time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.core import _dataset, _dataset_ids
from backend.middleware import BodyLimitMiddleware
from backend.routes import analyst, analytics, catalog, models, spatial

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("geopulse.api")


def create_app():
    app = FastAPI(title="GeoPulse AI API", version="0.7.0",
                  description="Dataset-aware geospatial event recurrence analytics")
    app.add_middleware(BodyLimitMiddleware)
    app.middleware("http")(request_logging)
    app.add_exception_handler(RequestValidationError, validation_error)
    for module in (catalog, models, analytics, spatial, analyst):
        app.include_router(module.router)
    return app


async def validation_error(request: Request, exc: RequestValidationError):
    # Return useful field diagnostics without reflecting arbitrary input or secrets.
    errors = [
        {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


async def request_logging(request: Request, call_next):
    started = time.perf_counter()
    request_id = uuid4().hex
    dataset_id = request.query_params.get("dataset", "nyc311")
    selected = dataset_id if dataset_id in _dataset_ids() else None
    token = _dataset.set(selected or "nyc311")
    try:
        if selected is None:
            response = JSONResponse(status_code=404, content={"detail": "Unknown dataset"})
        else:
            response = await call_next(request)
    except Exception:
        logger.exception("request_failed request_id=%s method=%s dataset=%s",
                         request_id, request.method, selected)
        response = JSONResponse(status_code=500, content={"detail": "Internal server error"})
    finally:
        _dataset.reset(token)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_complete request_id=%s method=%s path=%s dataset=%s status=%s duration_ms=%.1f",
        request_id, request.method, request.url.path, selected or "unknown", response.status_code,
        (time.perf_counter() - started) * 1000,
    )
    return response


app = create_app()
