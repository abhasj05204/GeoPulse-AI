from geopulse.genai.facts import trend_facts, risk_facts


def test_trends_use_actual_equal_calendar_windows():
    data = {"data_scope": "observed", "daily": [
        {"created_date": f"2025-01-{i:02}", "complaint_count": 1 if i <= 7 else 2}
        for i in range(1, 15)
    ]}
    facts = {fact.id: fact.text for fact in trend_facts(data)}
    assert "21" in facts["trends.total"]
    assert "+100.0%" in facts["trends.week"]
    data["daily"].pop(0)
    assert "trends.week" not in {fact.id for fact in trend_facts(data)}


def test_risk_rank_is_deterministic_and_counts_all_cells():
    data = {"as_of": "2025-01-01", "cells": [
        {"cx": 2, "cy": 0, "latitude": 40.7, "longitude": -73.9,
         "risk_level": "High", "recurrence_probability": 0.8},
        {"cx": 1, "cy": 0, "latitude": 40.7, "longitude": -73.9,
         "risk_level": "High", "recurrence_probability": 0.8},
    ]}
    facts = {fact.id: fact.text for fact in risk_facts(data)}
    assert "grid (1, 0)" in facts["risk.top1"]
    assert "2 high" in facts["risk.counts"]
