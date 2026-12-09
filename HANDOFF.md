# Handoff

- `core/llm.py`: removed automatic `ThinkingConfig(MINIMAL)`; requests omit the optional parameter for all model/stage combinations until model-specific support is verified.
- `tests/test_llm.py`: assert omission for Gemini 3.1 Flash Lite and 3.5 Flash Lite, plus existing Gemini 3.8 and non-vision coverage.
- Tests run: `./venv/Scripts/python.exe -m pytest -q` — 305 passed.
- Windows equivalent: `.\venv\Scripts\python.exe -m pytest -q`.
- Choice: thinking configuration is stale/unsafe without verified per-model SDK support, so omit it rather than risk a 400.
