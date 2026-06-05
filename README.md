# Zalando FAQ RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers customer questions using Zalando FAQ documents. Built with LangChain, ChromaDB, and Streamlit — every answer is grounded in retrieved FAQ content, never the model's general knowledge.

---

## Features

- **Hybrid retrieval** — combines semantic (ChromaDB dense search) and keyword (BM25) retrieval via Reciprocal Rank Fusion
- **Multi-query expansion** — generates rephrased queries to improve recall on paraphrased questions
- **Relevance filtering** — `EmbeddingsFilter` discards loosely related chunks before they reach the LLM
- **RAGAS evaluation** — built-in Streamlit page scores Faithfulness and Answer Relevancy without ground-truth labels
- **Source citations** — every answer links back to the exact FAQ pages used

---

## Architecture

```
input_files/*.docx
        │
        ▼  convert.py (docx → PDF)
data/*.pdf
        │
        ▼  ingestion.py (PyPDFLoader + RecursiveCharacterTextSplitter)
        │
        ▼  vectorstore.py (text-embedding-3-small → ChromaDB)
chroma_db/  ◄── persisted to disk
        │
        ▼  app.py (Streamlit)
                │
                ├─► ChromaDB semantic retriever (k=8)
                ├─► BM25 keyword retriever      (k=8)
                │
                ▼  EnsembleRetriever (50% semantic + 50% BM25, RRF)
                │
                ▼  MultiQueryRetriever (query expansion via GPT)
                │
                ▼  ContextualCompressionRetriever + EmbeddingsFilter (≥ 0.50)
                │
                ▼  chain.py  →  {"answer": str, "sources": list[Document]}
                │
                ▼  Streamlit chat UI + source citations
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | `gpt-3.5-turbo` via LangChain |
| Embeddings | `text-embedding-3-small` |
| Vector store | ChromaDB (FAISS fallback) |
| RAG framework | LangChain LCEL |
| Frontend | Streamlit |
| Evaluation | RAGAS (Faithfulness + Answer Relevancy) |
| Testing | pytest |

---

## Setup

### Prerequisites

- Python 3.10+
- An OpenAI API key
- Microsoft Word or LibreOffice (for the `.docx` → PDF conversion step)

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\Activate.ps1    # Windows PowerShell
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure your API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-your-key-here
```

### 4. Convert FAQ documents to PDFs

```bash
python convert.py
```

Reads `.docx` files from `input_files/` and writes PDFs to `data/`. Already-converted files are skipped (idempotent).

> **Linux:** install LibreOffice first: `apt install libreoffice`

### 5. Build the vector store

```bash
python ingestion.py
```

Chunks the PDFs, embeds them with `text-embedding-3-small`, and persists the index to `chroma_db/`. Takes 1–2 minutes and consumes a small number of OpenAI Embedding API tokens.

### 6. Launch the chatbot

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. The **Evaluation** page is accessible from the sidebar.

---

## Usage

1. Type a question in the chat input
2. The bot retrieves relevant FAQ passages and generates an answer using only that context
3. Expand **Sources** beneath each answer to see which document pages were cited
4. If a question falls outside the FAQ, the bot responds: *"I don't have that information in the FAQ"*

**Example questions**

- *What payment methods does Zalando accept?*
- *How do I return an item?*
- *What is Zalando's sizing guide?*
- *How long does delivery take?*

---

## Evaluation

Navigate to **Evaluation** in the Streamlit sidebar to run RAGAS scoring:

| Metric | What it measures |
|---|---|
| **Faithfulness** | Are all claims grounded in the retrieved context? (hallucination check) |
| **Answer Relevancy** | Does the answer address the question asked? |

Both metrics are reference-free — no hand-labelled ground truth required. Scores range from 0 to 1; higher is better.

---

## Running Tests

Tests cover ingestion, vector store error paths, and evaluation helpers. They run without a live API key.

```bash
OPENAI_API_KEY=test pytest tests/ -v
```

---

## Project Structure

```
rag_project/
├── app.py               # Streamlit chat UI
├── chain.py             # LCEL RAG chain
├── config.py            # Constants and env vars
├── convert.py           # .docx → PDF conversion script
├── evaluation.py        # RAGAS evaluation helpers
├── ingestion.py         # PDF loading and chunking
├── vectorstore.py       # ChromaDB create / load / retrieve
├── requirements.txt
├── pages/
│   └── 1_Evaluation.py  # Streamlit evaluation page
├── tests/
│   ├── test_evaluation.py
│   ├── test_ingestion.py
│   └── test_vectorstore.py
└── figures/
    └── Zalando_201x_logo.svg.png
```

---

## Configuration

All tunable parameters are in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `LLM_MODEL` | `gpt-3.5-turbo` | Answer generation model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `RETRIEVER_K` | `8` | Chunks fetched per query per retriever |
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `CHROMA_PERSIST_DIR` | `chroma_db/` | Vector store location |

After changing `CHUNK_SIZE`, `CHUNK_OVERLAP`, or `EMBEDDING_MODEL`, delete `chroma_db/` and re-run `python ingestion.py`.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ValueError: OPENAI_API_KEY is not set` | Create `.env` with your key |
| `FileNotFoundError: Vector store not found` | Run `python ingestion.py` |
| `FileNotFoundError: No PDF files found` | Run `python convert.py` first |
| Bot always says "I don't have that information" | Delete `chroma_db/` and re-run `python ingestion.py` once |
| Sources show irrelevant documents | Raise `similarity_threshold` in `app.py` (e.g. `0.70`) |
| `ModuleNotFoundError` on startup | Activate the virtual environment |
| `sqlite3` error on Linux | Uninstall `langchain-chroma` to use the FAISS fallback |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |

For a deeper reference — module API, design decisions, and a full problems & fixes log — see [DOCUMENTATION.md](DOCUMENTATION.md).
