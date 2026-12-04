"""Application composition; business logic lives in routes and services."""
import logging
import os
import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.core import _dataset, _dataset_ids
from backend.middleware import BodyLimitMiddleware
from backend.services.integrity import publication_signature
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
    errors = []
    for error in exc.errors():
        kind = error["type"]
        # Unknown field names and dictionary keys are user-controlled too.
        location = list(error["loc"])
        if kind == "extra_forbidden":
            location = location[:-1] + ["<unknown field>"]
        if "features" in location:
            index = location.index("features")
            location = location[:index + 1]
        errors.append({"loc": location, "msg": error["msg"] if kind != "extra_forbidden"
                       else "Unexpected field", "type": kind})
    return JSONResponse(status_code=422, content={"detail": errors})


async def request_logging(request: Request, call_next):
    started = time.perf_counter()
    request_id = uuid4().hex
    dataset_id = request.query_params.get("dataset", "nyc311")
    selected = None
    token = _dataset.set("nyc311")
    try:
        selected = dataset_id if dataset_id in _dataset_ids() else None
        _dataset.set(selected or "nyc311")
        if selected is None:
            response = JSONResponse(status_code=404, content={"detail": "Unknown dataset"})
        else:
            # Health, catalog and independent clustering do not depend on a published bundle.
            guarded = request.url.path.startswith("/api/") and request.url.path not in {
                "/api/health", "/api/datasets", "/api/hotspots", "/api/ai/status", "/api/ai/summary", "/api/release",
            }
            signature = publication_signature() if guarded else None
            response = await call_next(request)
            if guarded and publication_signature() != signature:
                response = JSONResponse(status_code=503, content={"detail": "Dataset changed; retry"})
    except HTTPException as exc:
        response = JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    except Exception:
        logger.error("request_failed request_id=%s method=%s dataset=%s",
                     request_id, request.method, selected)
        response = JSONResponse(status_code=500, content={"detail": "Internal server error"})
    finally:
        _dataset.reset(token)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    logger.info(
        "request_complete request_id=%s method=%s path=%s dataset=%s status=%s duration_ms=%.1f",
        request_id, request.method, getattr(request.scope.get("route"), "path", "unmatched"),
        selected or "unknown", response.status_code,
        (time.perf_counter() - started) * 1000,
    )
    return response


app = create_app()
