"""Historical analytics API."""
from datetime import date

from fastapi import APIRouter

from backend.services.analytics import daily_trends, summarize_history

router = APIRouter(tags=["Analytics"])


@router.get("/api/analytics/summary")
def analytics_summary():
    return summarize_history()


@router.get("/api/analytics/trends")
def analytics_trends(start: date | None = None, end: date | None = None):
    return daily_trends(start, end)
