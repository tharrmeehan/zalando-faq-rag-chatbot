# RAG Evaluation Metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a RAGAS-powered Evaluation page to the Streamlit app that runs Faithfulness and Answer Relevancy scoring on user-supplied questions.

**Architecture:** A new `evaluation.py` module holds pure functions for running the chain over a list of questions and calling RAGAS — fully testable without touching the UI. A new Streamlit page at `pages/1_Evaluation.py` handles the UI: question text area → run button → progress bar → summary metric cards + per-question score table.

**Tech Stack:** RAGAS 0.4.3 (`ragas.metrics.collections`), `datasets` 4.8.4, Streamlit multi-page app, LangChain LCEL chain (reused from existing modules).

---

## File Map

| Action | Path | Responsibility |
|---|---|---|
| Modify | `requirements.txt` | Pin `ragas==0.4.3`, `datasets==4.8.4` |
| Create | `evaluation.py` | Pure functions: `collect_results`, `score_results` |
| Create | `tests/test_evaluation.py` | Unit tests for `collect_results` (chain mocked) |
| Create | `pages/1_Evaluation.py` | Streamlit evaluation UI |

---

## Task 1: Pin new dependencies in requirements.txt

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add ragas and datasets to requirements.txt**

Open `requirements.txt` and add these two lines after `pytest==9.0.2`:

```
ragas==0.4.3
datasets==4.8.4
```

Final file should look like:

```
langchain==1.2.12
langchain-core==1.2.19
langchain-openai==1.1.11
langchain-chroma==1.1.0
langchain-community==0.4.1
langchain-classic==1.0.3
langchain-text-splitters==1.1.1
chromadb==1.5.5
openai==2.29.0
streamlit==1.55.0
python-dotenv==1.2.2
pypdf==6.9.1
rank-bm25==0.2.2
docx2pdf==0.1.8
pytest==9.0.2
ragas==0.4.3
datasets==4.8.4
```

- [ ] **Step 2: Verify the packages are importable**

```bash
python -c "from ragas.metrics.collections import Faithfulness, AnswerRelevancy; from ragas import evaluate, EvaluationDataset; print('OK')"
```

Expected output: `OK`

- [ ] **Step 3: Commit**

```bash
git add requirements.txt
git commit -m "chore: pin ragas==0.4.3 and datasets==4.8.4"
```

---

## Task 2: Write failing tests for evaluation helpers

**Files:**
- Create: `tests/test_evaluation.py`

- [ ] **Step 1: Write the tests**

Create `tests/test_evaluation.py` with this content:

```python
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from evaluation import collect_results


def _make_chain(answer: str, sources: list[Document]):
    """Return a mock chain whose .invoke() returns a fixed result."""
    chain = MagicMock()
    chain.invoke.return_value = {"answer": answer, "sources": sources}
    return chain


def test_collect_results_returns_one_sample_per_question():
    """collect_results produces one dict per question."""
    chain = _make_chain("42 days.", [Document(page_content="Returns take 42 days.")])
    samples = collect_results(["How long do returns take?"], chain)
    assert len(samples) == 1


def test_collect_results_sample_has_required_ragas_keys():
    """Each sample has user_input, response, and retrieved_contexts."""
    chain = _make_chain("42 days.", [Document(page_content="Returns take 42 days.")])
    sample = collect_results(["How long do returns take?"], chain)[0]
    assert "user_input" in sample
    assert "response" in sample
    assert "retrieved_contexts" in sample


def test_collect_results_maps_question_and_answer():
    """user_input equals the question; response equals the chain answer."""
    chain = _make_chain("42 days.", [Document(page_content="Returns take 42 days.")])
    sample = collect_results(["How long do returns take?"], chain)[0]
    assert sample["user_input"] == "How long do returns take?"
    assert sample["response"] == "42 days."


def test_collect_results_extracts_page_content_as_contexts():
    """retrieved_contexts is a list of page_content strings from sources."""
    docs = [
        Document(page_content="Returns take 42 days."),
        Document(page_content="Free returns for all customers."),
    ]
    chain = _make_chain("42 days.", docs)
    sample = collect_results(["How long do returns take?"], chain)[0]
    assert sample["retrieved_contexts"] == [
        "Returns take 42 days.",
        "Free returns for all customers.",
    ]


def test_collect_results_handles_multiple_questions():
    """collect_results processes all questions in order."""
    chain = MagicMock()
    chain.invoke.side_effect = [
        {"answer": "Answer 1", "sources": [Document(page_content="ctx1")]},
        {"answer": "Answer 2", "sources": [Document(page_content="ctx2")]},
    ]
    samples = collect_results(["Q1", "Q2"], chain)
    assert len(samples) == 2
    assert samples[0]["user_input"] == "Q1"
    assert samples[1]["user_input"] == "Q2"


def test_collect_results_empty_sources_gives_empty_contexts():
    """An empty sources list produces an empty retrieved_contexts list."""
    chain = _make_chain("I don't have that information in the FAQ.", [])
    sample = collect_results(["Random question"], chain)[0]
    assert sample["retrieved_contexts"] == []
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
OPENAI_API_KEY=test pytest tests/test_evaluation.py -v
```

Expected: `ModuleNotFoundError: No module named 'evaluation'` (or similar import error) — confirms tests are wired up correctly and `evaluation.py` doesn't exist yet.

- [ ] **Step 3: Commit the failing tests**

```bash
git add tests/test_evaluation.py
git commit -m "test: add failing tests for collect_results evaluation helper"
```

---

## Task 3: Implement `evaluation.py`

**Files:**
- Create: `evaluation.py`

- [ ] **Step 1: Create `evaluation.py`**

```python
from langchain_core.runnables import Runnable

from ragas import EvaluationDataset, evaluate
from ragas.metrics.collections import AnswerRelevancy, Faithfulness


def collect_results(questions: list[str], chain: Runnable) -> list[dict]:
    """Run the RAG chain for each question and collect RAGAS-formatted samples.

    Args:
        questions: List of question strings to evaluate.
        chain: An LCEL chain whose .invoke({"question": str}) returns
               {"answer": str, "sources": list[Document]}.

    Returns:
        List of dicts with keys user_input, response, retrieved_contexts —
        ready for EvaluationDataset.from_list().
    """
    samples = []
    for question in questions:
        result = chain.invoke({"question": question})
        samples.append(
            {
                "user_input": question,
                "response": result["answer"],
                "retrieved_contexts": [
                    doc.page_content for doc in result["sources"]
                ],
            }
        )
    return samples


def score_results(samples: list[dict]) -> "pandas.DataFrame":
    """Run RAGAS Faithfulness and AnswerRelevancy over the collected samples.

    Args:
        samples: Output of collect_results() — list of RAGAS sample dicts.

    Returns:
        A pandas DataFrame with one row per question and columns:
        user_input, response, retrieved_contexts, faithfulness, answer_relevancy.
    """
    dataset = EvaluationDataset.from_list(samples)
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), AnswerRelevancy()],
    )
    return result.to_pandas()
```

- [ ] **Step 2: Run tests to confirm they pass**

```bash
OPENAI_API_KEY=test pytest tests/test_evaluation.py -v
```

Expected output:

```
tests/test_evaluation.py::test_collect_results_returns_one_sample_per_question PASSED
tests/test_evaluation.py::test_collect_results_sample_has_required_ragas_keys PASSED
tests/test_evaluation.py::test_collect_results_maps_question_and_answer PASSED
tests/test_evaluation.py::test_collect_results_extracts_page_content_as_contexts PASSED
tests/test_evaluation.py::test_collect_results_handles_multiple_questions PASSED
tests/test_evaluation.py::test_collect_results_empty_sources_gives_empty_contexts PASSED

6 passed
```

- [ ] **Step 3: Run full test suite to confirm no regressions**

```bash
OPENAI_API_KEY=test pytest tests/ -v
```

Expected: all existing tests still pass alongside the 6 new ones.

- [ ] **Step 4: Commit**

```bash
git add evaluation.py
git commit -m "feat: add evaluation.py with collect_results and score_results helpers"
```

---

## Task 4: Create the Streamlit evaluation page

**Files:**
- Create: `pages/1_Evaluation.py`

The page mirrors `app.py`'s chain-loading logic under its own `@st.cache_resource` (so it doesn't import `app.py`'s top-level Streamlit rendering code), then drives the RAGAS evaluation from `evaluation.py`.

- [ ] **Step 1: Create `pages/` directory**

```bash
mkdir -p pages
```

- [ ] **Step 2: Create `pages/1_Evaluation.py`**

```python
import logging
from pathlib import Path

import openai
import pandas as pd
import streamlit as st
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.document_compressors import EmbeddingsFilter
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from chain import build_rag_chain
from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, LLM_MODEL, RETRIEVER_K
from evaluation import collect_results, score_results
from ingestion import chunk_documents, load_all_pdfs
from vectorstore import get_retriever, load_vectorstore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LOGO_PATH = Path(__file__).parent.parent / "figures" / "Zalando_201x_logo.svg.png"

st.set_page_config(page_title="Zalando FAQ — Evaluation", page_icon="🟠")

st.markdown(
    """
    <style>
    .stChatInput textarea:focus {
        border-color: #FF6900 !important;
        box-shadow: 0 0 0 1px #FF6900 !important;
    }
    details summary span { color: #FF6900 !important; }
    a { color: #FF6900 !important; }
    .zalando-header-divider {
        border: none;
        border-top: 3px solid #FF6900;
        margin: 0.25rem 0 1.25rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

col_logo, col_title = st.columns([1, 4], vertical_alignment="center")
with col_logo:
    st.image(str(LOGO_PATH), width=110)
with col_title:
    st.markdown("## RAG Evaluation")
    st.caption(
        "Measure Faithfulness and Answer Relevancy using RAGAS. "
        "Enter one question per line, then click Run."
    )

st.markdown('<hr class="zalando-header-divider">', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading knowledge base...")
def load_chain():
    """Load the vector store and build the RAG chain once at startup.

    Returns:
        The assembled LCEL RAG chain.
    """
    try:
        vectorstore = load_vectorstore()
    except FileNotFoundError:
        st.error("Vector store not found. Run `python ingestion.py` first to build it.")
        st.stop()

    data_dir = str(Path(__file__).parent.parent / "data")
    try:
        raw_docs = load_all_pdfs(data_dir)
    except FileNotFoundError:
        st.error(
            "PDF files not found. Run `python convert.py` then `python ingestion.py` first."
        )
        st.stop()
    chunks = chunk_documents(raw_docs, CHUNK_SIZE, CHUNK_OVERLAP)

    semantic_retriever = get_retriever(vectorstore, k=RETRIEVER_K)
    bm25_retriever = BM25Retriever.from_documents(chunks, k=RETRIEVER_K)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=ensemble_retriever, llm=llm
    )
    embeddings_filter = EmbeddingsFilter(
        embeddings=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        similarity_threshold=0.50,
    )
    retriever = ContextualCompressionRetriever(
        base_compressor=embeddings_filter,
        base_retriever=multi_query_retriever,
    )
    return build_rag_chain(retriever)


DEFAULT_QUESTIONS = """\
What payment methods does Zalando accept?
How do I return an item?
How long does delivery take?
What is Zalando's sizing guide?
How do I track my order?\
"""

questions_input = st.text_area(
    "Questions (one per line)",
    value=DEFAULT_QUESTIONS,
    height=180,
)

run_button = st.button("Run Evaluation", type="primary")

if run_button:
    questions = [q.strip() for q in questions_input.splitlines() if q.strip()]
    if not questions:
        st.warning("Enter at least one question.")
        st.stop()

    try:
        chain = load_chain()
    except Exception as exc:
        st.error(f"Failed to load chain: {exc}")
        st.stop()

    progress = st.progress(0, text="Running evaluation…")
    samples = []

    try:
        for i, question in enumerate(questions):
            result = chain.invoke({"question": question})
            samples.append(
                {
                    "user_input": question,
                    "response": result["answer"],
                    "retrieved_contexts": [
                        doc.page_content for doc in result["sources"]
                    ],
                }
            )
            progress.progress((i + 1) / len(questions), text=f"Evaluated {i + 1}/{len(questions)} questions…")
    except openai.AuthenticationError:
        st.error("Invalid OpenAI API key. Check your .env file.")
        st.stop()
    except openai.RateLimitError:
        st.error("Rate limit reached. Wait a moment and try again.")
        st.stop()
    except openai.APIError as exc:
        st.error(f"OpenAI API error: {exc}")
        st.stop()

    progress.progress(1.0, text="Scoring with RAGAS…")

    try:
        scores_df = score_results(samples)
    except Exception as exc:
        st.error(f"RAGAS scoring failed: {exc}")
        st.stop()

    progress.empty()

    # --- Summary cards ---
    avg_faithfulness = scores_df["faithfulness"].mean()
    avg_relevancy = scores_df["answer_relevancy"].mean()

    st.markdown("### Results")
    col1, col2 = st.columns(2)
    col1.metric(
        "Avg Faithfulness",
        f"{avg_faithfulness:.2f}",
        help="Are all claims in the answer supported by the retrieved context? (0–1, higher is better)",
    )
    col2.metric(
        "Avg Answer Relevancy",
        f"{avg_relevancy:.2f}",
        help="Does the answer address the question asked? (0–1, higher is better)",
    )

    # --- Per-question table ---
    display_df = scores_df[["user_input", "response", "faithfulness", "answer_relevancy"]].copy()
    display_df["response"] = display_df["response"].str[:80] + "…"
    display_df.columns = ["Question", "Answer (preview)", "Faithfulness", "Answer Relevancy"]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )
```

- [ ] **Step 3: Verify the page loads without errors**

With the virtual environment active and a valid `.env` file, start the app:

```bash
streamlit run app.py
```

Then navigate to the **Evaluation** page in the sidebar. Confirm:
- The page loads without a Python traceback
- The text area is pre-populated with 5 example questions
- The "Run Evaluation" button is visible

Do NOT click Run yet (that requires the vector store and OpenAI API calls).

- [ ] **Step 4: Commit**

```bash
git add pages/1_Evaluation.py
git commit -m "feat: add RAGAS evaluation page (Faithfulness + Answer Relevancy)"
```

---

## Task 5: End-to-end smoke test

Requires: vector store built (`python ingestion.py` already run), valid `OPENAI_API_KEY` in `.env`.

- [ ] **Step 1: Run the app and open the Evaluation page**

```bash
streamlit run app.py
```

Navigate to **Evaluation** in the sidebar.

- [ ] **Step 2: Run evaluation with the default questions**

Click **Run Evaluation**. Confirm:
- Progress bar advances question by question
- "Scoring with RAGAS…" text appears after all answers are collected
- Two metric cards appear with scores between 0 and 1
- A table with 5 rows appears showing Question, Answer (preview), Faithfulness, Answer Relevancy

- [ ] **Step 3: Test error path — empty input**

Clear the text area completely and click **Run Evaluation**.

Expected: `st.warning("Enter at least one question.")` appears, no crash.

- [ ] **Step 4: Run the full test suite one final time**

```bash
OPENAI_API_KEY=test pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 5: Final commit**

```bash
git add -A
git commit -m "feat: complete RAGAS evaluation page with Faithfulness and Answer Relevancy"
```
