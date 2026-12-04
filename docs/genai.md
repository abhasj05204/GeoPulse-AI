# Generative AI analyst

GeoPulse's read-only analyst is an optional language-model selection layer over deterministic geospatial ML outputs. It uses Gemini 3.8 Flash by default through the stateless Interactions REST API. It is not an autonomous agent, engineering inspection, earthquake forecast, or replacement for the fitted recurrence model.

## Grounding architecture

1. Validate the question and explicit topic, date range or coordinates.
2. Retrieve evidence from the selected dataset using existing API/services; do not generate or run arbitrary queries or code.
3. Compute compact factual statements from the actual analytical outputs. Each statement has an evidence ID and source endpoint. A missing source is recorded as unavailable, not filled with a fabricated value.
4. Send the question and a bounded evidence inventory to Gemini. The response schema allows only an answer/abstention status and current evidence IDs.
5. Independently validate the response, rejecting unknown IDs, duplicates, extra fields, malformed JSON and inconsistent states. Render the selected server-authored statements verbatim with source references and mandatory limitations.

This is constrained evidence selection rather than unrestricted generative prose. It prevents provider-generated numbers or unsupported factual text from entering the rendered answer. It does not prove that the selected facts are relevant or sufficient, that underlying artifacts are correct, or that the model will always abstain appropriately. The user can inspect all evidence and its provenance. SHAP is approximate attribution, not causality. Relative risk bands are not severity classes. Historical estimates do not represent live monitoring or safety advice.

## Supported context

- Risk: all-cell counts, top five known cells, probability, relative bands and explicit snapshot/forecast dates.
- Trends: inclusive date filters, recorded-event total, peak day, recent monthly totals, equal seven-day comparisons when all fourteen days are available. Partial months and missing dates are not interpreted as full coverage.
- Model: selected model, holdout start, calibrated metrics, prior baseline and raw/calibrated Brier scores.
- Importance: bounded global SHAP and permutation feature importance.
- Anomalies: flagged counts and top flagged cells, not confirmed incidents.
- Location: exact known cell resolved using trained CRS and grid, recurrence probability and optional local SHAP contributions. No nearest-cell extrapolation. If optional SHAP is unavailable, the prediction may still be explained without attribution.

Automatic topic retrieval uses keyword matching; explicit topic/date/coordinate controls take precedence. It does not parse arbitrary natural-language date ranges or locations. Use the structured inputs for those. Unknown cells return 404. Outside study bounds or invalid scope returns 422. Missing optional sources are listed in the inventory. Dataset identity and historical risk scope remain visible even if Gemini does not select those particular facts.

## API

`GET /api/ai/status` reports whether a provider key is configured (not whether it is valid). Example requests:

```json
{"question":"Which known cells have the highest recurrence probability?","topic":"risk"}
```

```json
{"question":"Compare weekly recorded activity.","topic":"trends","start":"2024-12-01","end":"2024-12-31"}
```

```json
{"question":"Explain this cell's prediction.","topic":"location","location":{"latitude":34,"longitude":-117}}
```

POST these to `/api/ai/ask?dataset=usgs_socal` or the desired trained dataset. The location example is illustrative; use `/api/features/sample` to obtain a known cell. With no dataset parameter NYC remains the default. Response fields:

- `summary`: server-rendered facts and limitations, never raw provider prose.
- `status`: answered, insufficient or fallback.
- `mode`: gemini or local.
- `provider_model` and `provider_error`: sanitized provider outcome.
- `citations`: selected source-backed statements.
- `evidence_used`: complete bounded inventory, unavailable sources and limitations.

The legacy `POST /api/ai/summary` accepts caller-supplied JSON and explicitly labels it unverified. It is limited to 24 fields, 12,000 UTF-8 bytes overall and 2,000 bytes per field; avoid submitting confidential or personal data. This route does not authenticate the supplied values or transform them into official model evidence. The dashboard uses the server-managed ask route instead.

## Provider configuration and resilience

Set `GEMINI_API_KEY` server-side and optionally `GEMINI_MODEL=gemini-3.8-flash`. The client uses Google's documented `steps[].content[]` REST response (not the SDK's convenience output_text property), structured JSON response format and `store=false`. It sends the question and bounded facts to the external provider; store=false does not guarantee no provider-side processing or retention. Review the applicable provider data terms before sending sensitive information.

The request is stateless, with no tool use, redirects, automatic retries or conversation history. It uses a 5-second connect and 45-second read timeout, a 1,024 output-token request budget and a two-call concurrent provider limit per process. Missing key, invalid model configuration, busy provider slots, quota, timeout, malformed responses and provider errors produce a clearly labelled local evidence fallback, not an asserted answer. No raw provider error, credential or generated prose is returned. Insufficient evidence is distinct from fallback. The context is capped at 36 facts and 16,000 UTF-8 bytes before prompt framing, with at most six selected IDs.

The transport also enforces process-local rolling attempt limits (defaults: 10/minute and 100/24 hours; configure GEMINI_REQUESTS_PER_MINUTE and GEMINI_REQUESTS_PER_DAY). Zero disables paid attempts. Failed attempts count. These limits are not distributed or persistent across restarts and are not a billing cap. Before a publicly accessible deployment, add suitable request/authentication and provider spending controls. Gemini availability and supported model IDs may change.

## Verification

The normal test suite uses mocked provider responses, including malformed output, injection attempts, unknown IDs, credential errors and unavailable sources. The real artifact workflow uses saved USGS data/model artifacts for risk, trends, evaluation, importance, anomalies and location evidence. It separately performs a single live Gemini request if a GitHub Actions `GEMINI_API_KEY` secret is configured; otherwise it explicitly reports a skip. A mocked transport is not live provider verification.

References: [Google Gemini structured output documentation](https://ai.google.dev/gemini-api/docs/structured-output) and [Gemini API getting started / stateless REST responses](https://ai.google.dev/gemini-api/docs/get-started).
