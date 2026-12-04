"""Compatibility helper for caller-supplied, explicitly unverified evidence."""
import json

from geopulse.genai.grounding import Evidence, Fact, answer_question


def supplied_evidence(data):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > 12000:
        raise ValueError("Caller-supplied evidence exceeds 12,000 UTF-8 bytes")
    if len(data) > 24:
        raise ValueError("Caller-supplied evidence may have at most 24 top-level fields")
    facts = []
    for i, (key, value) in enumerate(data.items(), 1):
        content = json.dumps({key: value}, ensure_ascii=False, allow_nan=False)
        if len(content.encode("utf-8")) > 2000:
            raise ValueError("A caller-supplied evidence field exceeds 2,000 UTF-8 bytes")
        facts.append(Fact(f"supplied.{i}", "caller-supplied", content))
    return Evidence(tuple(facts), ("Caller-supplied data is not verified by GeoPulse. "
                                  "Do not treat it as an official analytical result.",))


def summarize(question: str, evidence: dict) -> str:
    return answer_question(question, supplied_evidence(evidence))["summary"]
