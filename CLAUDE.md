# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Retrieval-Augmented Generation (RAG) chatbot answering questions from the Zalando FAQ, using ChromaDB for vector storage and GPT-4o for generation, served via a Streamlit UI.

## Commands

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Build vector store (must run before app)
python ingestion.py

# Run app
streamlit run app.py

# Run tests
pytest tests/

# Run a single test file
pytest tests/test_ingestion.py -v
```

## Architecture

Data flow: `ingestion.py` → `vectorstore.py` → `chain.py` → `app.py`

- **`config.py`** — Single source of truth for all constants and env vars. Raises `ValueError` at import if `OPENAI_API_KEY` is missing.
- **`ingestion.py`** — Stateless functions for loading PDFs/URLs and chunking with `RecursiveCharacterTextSplitter`. Run once to populate `chroma_db/`.
- **`vectorstore.py`** — Creates/loads a ChromaDB vector store with `text-embedding-3-small` embeddings. Falls back to FAISS if ChromaDB import fails. `load_vectorstore()` raises `FileNotFoundError` if `chroma_db/` is missing/empty.
- **`chain.py`** — Assembles the LCEL RAG chain: retriever → prompt → `gpt-3.5-turbo`. The prompt instructs the model to answer only from retrieved context or say "I don't have that information in the FAQ."
- **`app.py`** — Streamlit entry point. Loads vectorstore and chain via `@st.cache_resource` on first run. Maintains chat history in `st.session_state`. Shows source document metadata (file + page) under each answer.

## Key Conventions

- **Functional style** — pure functions preferred; classes only for Streamlit state or when LangChain requires them.
- **Type hints and Google-style docstrings** on every public function.
- **Error handling** — wrap all OpenAI calls in `try/except`, catching `APIError`, `RateLimitError`, and `AuthenticationError` specifically. Surface errors via `st.error()`, never crash the app.
- Use `pathlib.Path` for all file paths.

## Tech Stack

| Component | Technology |
|---|---|
| LLM | `gpt-3.5-turbo` via `langchain_openai.ChatOpenAI` |
| Embeddings | `text-embedding-3-small` via `langchain_openai.OpenAIEmbeddings` |
| Vector DB | ChromaDB (persisted to `chroma_db/`), FAISS fallback |
| Framework | LangChain (LCEL) |
| Frontend | Streamlit |

## Environment

Requires a `.env` file with `OPENAI_API_KEY=sk-...`. The `chroma_db/` directory is auto-created by ChromaDB after running `ingestion.py`.
