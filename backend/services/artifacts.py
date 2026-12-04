"""Validated, bounded cache for server-managed JSON and CSV reports."""
import json

import pandas as pd
from fastapi import HTTPException

from backend.cache import ArtifactCache

json_cache = ArtifactCache(24)
csv_cache = ArtifactCache(8)


def _json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("JSON artifact must contain an object")
    # Reject NaN/Infinity before Starlette attempts JSON serialization.
    json.dumps(value, allow_nan=False)
    return value


def read_json(path):
    try:
        return json_cache.get(path, _json)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(503, "JSON artifact missing or invalid; rerun training") from exc


def _csv(path):
    return pd.read_csv(path)


def read_panel(path, required=()):
    try:
        frame = csv_cache.get(path, _csv)
        if frame.empty or not set(required).issubset(frame):
            raise ValueError("Missing or empty panel columns")
        return frame
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(503, "Processed panel missing or invalid; rerun training") from exc
