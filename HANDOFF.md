# Virality Simulator Handoff

## Current task: model fallback and user-facing failure messages

- `core/llm.py`: 404, 403, and 429 quota-exhaustion errors immediately mark a model unavailable and switch to the configured fallback. The fallback is remembered for subsequent model calls in the analysis; routing/unavailable state is reset at the start of a new pipeline or `try_brief` run.
- Retries are limited to timeouts, HTTP 500/503, and 429 errors that expose a retry delay. Retry waits use exponential backoff (or the provider-supplied 429 delay). Other 429 errors report a rate limit without retrying.
- When both configured models fail, the exception identifies model unavailability, rate limiting, or timeout. The incomplete vision-brief result also shows a specific user-facing tier note.
- `CALL_EVENTS` marks retry/fallback attempts, and `scripts/try_brief.py`'s Extra call explanation uses those entries.
- Added mocked tests for immediate fallback and remembered routing on 404/403/free-tier quota exhaustion, retry/no-retry 429 behavior, both-model errors, and user-facing message categories.

## Files changed

- `core/llm.py`
- `core/pipeline.py`
- `scripts/try_brief.py`
- `tests/test_llm.py`
- `tests/test_phase2.py`
- `tests/test_model_fallback.py`
- `tests/test_pipeline_failure_messages.py`
- `HANDOFF.md`

## Verification

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

Result: **303 passed**.

## Not verified / known gaps

- No live Gemini request was made for this change; provider errors are covered with mocked exceptions.
- Free-tier quota detection depends on quota wording in the provider exception message; provider wording changes may need additional matching cases.
