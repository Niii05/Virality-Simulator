# Handoff

- API key variable is `GEMINI_API_KEY` in both `app.py`'s Streamlit secrets transfer and `core/llm.py`'s `os.getenv` client lookup.
- Fixed startup ordering: the secrets-transfer helper was called before it had been imported, and its `NameError` was silently swallowed. It now runs after helper import on each Streamlit script execution, before any model call.
- Full suite: `./venv/Scripts/python.exe -m pytest -q` — 305 passed.
- Windows command: `.\venv\Scripts\python.exe -m pytest -q`.
