"""Deterministic facts derived from analytical outputs, not from an LLM."""
from datetime import date, timedelta
from math import isfinite

from geopulse.genai.grounding import Fact


def number(value, digits=4):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
        return f"{value:.{digits}f}"
    return "unavailable"


def risk_facts(data):
    cells = data["cells"]
    scope = (f"Event: {data.get('event_name', 'recorded event')}. Snapshot {data['as_of']}; observed through {data.get('observed_through')}; "
             f"target window {data.get('forecast_start')} to {data.get('forecast_end')}; coverage {data.get('sampling_method', 'unknown')}.")
    counts = {level: sum(row["risk_level"] == level for row in cells)
              for level in ("High", "Medium", "Low")}
    facts = [Fact("risk.scope", "/api/risks", scope),
             Fact("risk.counts", "/api/risks",
                  f"{len(cells)} known cells: {counts['High']} high, {counts['Medium']} medium, "
                  f"{counts['Low']} low relative recurrence risk.")]
    ranked = sorted(cells, key=lambda row: (-row["recurrence_probability"], row["cx"], row["cy"]))
    for index, row in enumerate(ranked[:5], 1):
        facts.append(Fact(f"risk.top{index}", "/api/risks",
            f"Rank {index} of known cells: grid ({row['cx']}, {row['cy']}), "
            f"centre ({row['latitude']:.5f}, {row['longitude']:.5f}), "
            f"recurrence probability {row['recurrence_probability']:.2%}, "
            f"relative band {row['risk_level']}."))
    return facts


def trend_facts(data):
    daily = sorted(data["daily"], key=lambda row: row["created_date"])
    if not daily:
        return []
    first, last = date.fromisoformat(daily[0]["created_date"]), date.fromisoformat(daily[-1]["created_date"])
    counts = {date.fromisoformat(row["created_date"]): row["complaint_count"] for row in daily}
    scope = data.get("data_scope", "unknown")
    facts = [Fact("trends.total", "/api/analytics/trends",
                  f"Recorded events: {sum(counts.values()):g} from {first} to {last} "
                  f"({len(counts)} reported days; {scope} panel).")]
    peak = max(counts, key=counts.get)
    facts.append(Fact("trends.peak", "/api/analytics/trends",
                      f"Highest recorded daily count in this range: {counts[peak]:g} on {peak}. "
                      "If tied, the earliest date is shown."))
    # Compare equal, complete calendar windows; do not silently fill missing days.
    recent = [last - timedelta(days=i) for i in range(7)]
    prior = [last - timedelta(days=i) for i in range(7, 14)]
    if all(day in counts for day in recent + prior):
        a, b = sum(counts[day] for day in prior), sum(counts[day] for day in recent)
        change = f"; change {(b - a) / a:+.1%}" if a else "; percent change undefined (zero prior count)"
        facts.append(Fact("trends.week", "/api/analytics/trends",
                          f"Equal seven-day windows: {prior[-1]} to {prior[0]}: {a:g}; "
                          f"{recent[-1]} to {recent[0]}: {b:g}{change}."))
    months = {}
    for day, count in counts.items():
        key = day.strftime("%Y-%m")
        months[key] = months.get(key, 0) + count
    for index, (month, total) in enumerate(list(months.items())[-3:], 1):
        facts.append(Fact(f"trends.month{index}", "/api/analytics/trends",
                          f"{month}: {total:g} recorded events within the requested/available dates "
                          "(month may be partial)."))
    return facts


def model_facts(report):
    name = report.get("best_model", "unknown")
    selected = report.get("selected_model_probability_metrics") or {}
    baseline = report.get("baseline") or {}
    facts = [Fact("model.selected", "/api/performance",
                  f"Selected model: {name}; chronological holdout begins "
                  f"{report.get('temporal_cutoff', 'unavailable')}.")]
    if selected:
        facts.append(Fact("model.metrics", "/api/performance",
                          f"{name} holdout average precision: {number(selected.get('pr_auc'))}; "
                          f"ROC-AUC: {number(selected.get('roc_auc'))}; "
                          f"Brier score: {number(selected.get('brier_score'))}."))
    if baseline:
        facts.append(Fact("model.baseline", "/api/performance",
                          f"Prior baseline holdout average precision: {number(baseline.get('pr_auc'))}."))
    calibration = report.get("calibration") or {}
    if calibration:
        facts.append(Fact("model.calibration", "/api/performance",
                          f"Holdout Brier before calibration: {number(calibration.get('raw_holdout_brier'))}; "
                          f"after calibration: {number(calibration.get('calibrated_holdout_brier'))}. "
                          "Lower Brier is better; calibration does not guarantee improvement."))
    return facts


def importance_facts(report, *, shap=False):
    key = "mean_abs_shap" if shap else "importance_mean"
    source = "/api/explain/shap" if shap else "/api/explain"
    label = "global mean absolute SHAP" if shap else "holdout permutation importance"
    prefix = "shap" if shap else "importance"
    rows = sorted(report.get("features", []), key=lambda row: row[key], reverse=True)
    return [Fact(f"{prefix}.{i}", source, f"{label}: {row['feature']} = {number(row[key], 6)}.")
            for i, row in enumerate(rows[:4], 1)]


def anomaly_facts(data):
    facts = [Fact("anomaly.count", "/api/anomalies",
                  f"Snapshot {data['as_of']}: {data['flagged_cells']} of {data['cell_count']} known "
                  f"cells flagged above development score threshold {number(data['threshold'])}.")]
    for index, row in enumerate([row for row in data["cells"] if row["is_anomaly"]][:3], 1):
        facts.append(Fact(f"anomaly.top{index}", "/api/anomalies",
                          f"Flagged grid ({row['cx']}, {row['cy']}), centre "
                          f"({row['latitude']:.5f}, {row['longitude']:.5f}), "
                          f"unusual activity score {number(row['anomaly_score'])}."))
    return facts


def location_facts(data):
    cell, pred = data["cell"], data["prediction"]
    facts = [Fact("location.prediction", "/api/predict/location",
                  f"Event: {data.get('event_name', 'recorded event')}. Known grid ({cell['cx']}, {cell['cy']}), centre "
                  f"({cell['latitude']:.5f}, {cell['longitude']:.5f}): "
                  f"{pred['recurrence_probability']:.2%} recurrence probability, "
                  f"{pred['risk_level']} relative band, model {pred['model_name']}; "
                  f"target window {data['forecast_start']} to {data['forecast_end']}.")]
    explanation = data.get("explanation")
    if explanation:
        facts.append(Fact("location.reference", "/api/predict/location",
                          f"SHAP reference probability {explanation['base_probability']:.2%}; "
                          f"explained probability {explanation['predicted_probability']:.2%}."))
        for index, row in enumerate(explanation["contributions"][:4], 1):
            facts.append(Fact(f"location.shap{index}", "/api/predict/location",
                              f"{row['feature']} = {number(row['value'])}; approximate SHAP "
                              f"contribution {row['shap_value'] * 100:+.3f} percentage points."))
    return facts
