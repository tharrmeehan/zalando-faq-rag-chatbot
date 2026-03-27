# RAG Evaluation Metrics — Design Spec

**Date:** 2026-03-27
**Status:** Approved

---

## Overview

Add a RAGAS-powered evaluation page to the Streamlit app. The page lets the user enter test questions, runs them through the existing RAG chain, and displays Faithfulness and Answer Relevancy scores per question and as averages. No ground truth is required — both metrics are reference-free (LLM-as-judge).

---

## Scope

**In scope:**
- New Streamlit page: `pages/1_Evaluation.py`
- Two RAGAS metrics: Faithfulness, Answer Relevancy
- UI: question text area → run button → progress bar → metric cards + per-question table
- New dependencies: `ragas`, `datasets`

**Out of scope:**
- Context Precision / Context Recall (require ground truth)
- Persisting or exporting evaluation results
- Scheduled / automated evaluation runs
- Evaluation of the retrieval pipeline independently from the chain

---

## Structure

```
rag_project/
├── app.py                        # unchanged — chat page
├── pages/
│   └── 1_Evaluation.py           # new — evaluation page
├── requirements.txt              # add ragas, datasets
└── docs/superpowers/specs/
    └── 2026-03-27-evaluation-metrics-design.md
```

Streamlit's multi-page convention: any `.py` file in `pages/` appears automatically in the sidebar. The `1_` prefix controls ordering (Evaluation appears below the Chat page).

---

## Chain Loading

`pages/1_Evaluation.py` cannot import `app.py` directly — doing so would re-execute all top-level Streamlit rendering code. Instead, the eval page defines its own `@st.cache_resource` `load_chain()` function containing the same logic (vectorstore load → BM25 → EnsembleRetriever → MultiQueryRetriever → EmbeddingsFilter → build_rag_chain). This duplicates ~30 lines but keeps `app.py` untouched.

The cache is warm on the eval page's first interaction; subsequent runs reuse it.

---

## UI Flow

1. **Header** — Zalando orange styling and logo, consistent with the chat page
2. **Question input** — `st.text_area("Questions", placeholder="Enter one question per line...")`, pre-populated with 3–5 representative FAQ example questions
3. **Run button** — `st.button("Run Evaluation")` triggers the pipeline
4. **Progress** — `st.progress` bar advances as each question completes (one tick per question)
5. **Results** (shown after all questions complete):
   - **Summary cards** — two `st.metric` widgets showing average Faithfulness and average Answer Relevancy (0–1)
   - **Per-question table** — `st.dataframe` with columns: Question, Answer (truncated to ~80 chars), Faithfulness, Answer Relevancy
6. **Error handling** — API failures caught and shown via `st.error()`, consistent with the chat page; the page never crashes

---

## RAGAS Data Flow

For each question `q`:

```
chain.invoke({"question": q})
    → {"answer": str, "sources": list[Document]}

contexts = [doc.page_content for doc in sources]
```

Collected across all questions into a RAGAS `EvaluationDataset`:

```python
from ragas import EvaluationDataset, evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy

samples = [
    {"user_input": q, "response": answer, "retrieved_contexts": contexts}
    for q, answer, contexts in results
]
dataset = EvaluationDataset.from_list(samples)
scores = evaluate(dataset, metrics=[Faithfulness(), AnswerRelevancy()])
```

RAGAS uses the project's existing `OPENAI_API_KEY` for its internal LLM-as-judge calls. No separate model config is needed.

---

## Metrics

| Metric | What it measures | Reference needed |
|---|---|---|
| Faithfulness | Are all claims in the answer supported by the retrieved context? Catches hallucination. | No |
| Answer Relevancy | Does the answer actually address the question? Catches vague or off-topic responses. | No |

Both scores are in [0, 1]. Higher is better.

---

## Dependencies

Add to `requirements.txt`:

```
ragas
datasets
```

Pin to exact installed versions before submission, consistent with existing dependencies.

---

## Error Handling

- Wrap the entire evaluation run in `try/except`, catching `openai.APIError`, `openai.RateLimitError`, `openai.AuthenticationError`
- If the chain fails to load (vector store missing), show `st.error()` with instructions to run `python ingestion.py` first
- If RAGAS scoring fails mid-run, show the partial results collected so far with a warning

---

## Out of Scope (previously listed in original design spec)

The original spec listed "Evaluation harness" as out of scope. This feature supersedes that exclusion for the specific scope above. All other out-of-scope items from the original spec remain unchanged.
