RAG Demo (Streamlit)

- Step-by-step demo to visualize a typical RAG pipeline:
  1) Chunking  2) Embeddings  3) Vector preview  4) Dot-product similarity  5) Retrieval  6) Prompt building + Answer  7) Result
- Default embeddings: Static JA (HF) `hotchpotch/static-embedding-japanese` (CPU OK).
- Works offline using local Count/TF-IDF vectors; LLM answering uses Gemini via `GEMINI_API_KEY`.

Quick start (uv):
- Install uv: https://github.com/astral-sh/uv
- uv sync
- uv run streamlit run streamlit_app.py

Streamlit Cloud:
- Deploy this repo; entrypoint: `streamlit_app.py`.
- Provide `GEMINI_API_KEY` via environment or secrets.

Notes:
- Config is centralized in `rag_demo/config.py`.
- Debug logs appear at the bottom of the app.
- Hugging Face model downloads on first run and is cached.
- LLM is Gemini by default (reads `.env` locally).
