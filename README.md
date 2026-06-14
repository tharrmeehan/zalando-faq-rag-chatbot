# Zalando FAQ RAG Chatbot

A retrieval-augmented generation system that answers Zalando customer-service questions exclusively from ingested FAQ documents. The architecture enforces strict grounding — the LLM cannot draw on its general training data — which eliminates hallucination for out-of-scope queries.

---

## Architecture

```
input_files/*.docx
        │
        ▼  convert.py          (docx → PDF via LibreOffice)
data/*.pdf
        │
        ▼  ingestion.py        (PyPDFLoader + RecursiveCharacterTextSplitter)
        │                       chunk_size=1000, overlap=200
        ▼  vectorstore.py      (text-embedding-3-small → ChromaDB, persisted)
chroma_db/
        │
        ▼  app.py              (Streamlit chat interface)
                ├─► ChromaDB semantic retriever      k=8
                ├─► BM25 keyword retriever           k=8
                │
                ▼  EnsembleRetriever                 50/50 RRF fusion
                │
                ▼  MultiQueryRetriever               query expansion via GPT
                │
                ▼  ContextualCompressionRetriever    EmbeddingsFilter ≥ 0.50
                │
                ▼  chain.py                          LCEL pipe → {answer, sources}
                │
                ▼  Streamlit UI + source citations
```

---

## Core Technical Stack

Python 3.10, LangChain LCEL, ChromaDB, FAISS (fallback), OpenAI `gpt-3.5-turbo`, `text-embedding-3-small`, BM25, RAGAS, Streamlit, pytest

---

## Key Methodologies

- **Hybrid retrieval with RRF** — dense (ChromaDB cosine similarity) and sparse (BM25 keyword) retrievers run in parallel; Reciprocal Rank Fusion merges their ranked lists, compensating for weaknesses of either method alone on short queries.

- **Multi-query expansion** — for each user question, the LLM generates two rephrasings before retrieval. This raises recall on paraphrased or ambiguous inputs without degrading precision.

- **Relevance filtering** — `EmbeddingsFilter` (threshold 0.50) discards retrieved chunks that are semantically distant from the query before they enter the prompt window, keeping the context clean.

- **Strict grounding prompt** — the system prompt explicitly forbids the LLM from drawing on outside knowledge. Unanswerable questions receive a fixed response rather than a plausible-but-wrong fabrication.

- **RAGAS evaluation (reference-free)** — Faithfulness and Answer Relevancy are scored without hand-labelled ground truth. Faithfulness checks that every claim in the answer is entailed by the retrieved context; Answer Relevancy checks that the answer addresses the question asked.

---

## Production Metrics & Validation

- RAGAS Faithfulness and Answer Relevancy both reported via the built-in Evaluation page (scores 0–1; higher is better).
- Retriever configuration tuned empirically: `k=8` per retriever, `chunk_size=1000 / overlap=200`, embedding filter at 0.50 similarity threshold.
- Test suite (`pytest tests/`) covers ingestion, vector store error paths, and evaluation helpers and runs without a live API key.

---

## Local Replication

Prerequisites: Python 3.10+, OpenAI API key, LibreOffice (Linux) or Word (macOS/Windows).

```bash
git clone https://github.com/tharrmeehan/zalando-faq-rag-chatbot.git
cd zalando-faq-rag-chatbot

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

echo "OPENAI_API_KEY=sk-your-key-here" > .env

python convert.py      # docx → PDF
python ingestion.py    # embed + persist to chroma_db/
streamlit run app.py   # http://localhost:8501
```

To run the reference-free RAGAS evaluation, open the **Evaluation** page in the Streamlit sidebar.

---

## Project Structure

```
├── app.py               # Streamlit chat UI
├── chain.py             # LCEL RAG chain
├── config.py            # Parameters and env vars
├── convert.py           # .docx → PDF
├── evaluation.py        # RAGAS helpers
├── ingestion.py         # PDF loading and chunking
├── vectorstore.py       # ChromaDB create / load / retrieve
├── pages/
│   └── 1_Evaluation.py  # Evaluation page
└── tests/
    ├── test_evaluation.py
    ├── test_ingestion.py
    └── test_vectorstore.py
```

All tunable parameters (`LLM_MODEL`, `EMBEDDING_MODEL`, `RETRIEVER_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `CHROMA_PERSIST_DIR`) are centralised in `config.py`. After changing chunking or embedding settings, delete `chroma_db/` and re-run `ingestion.py`.
