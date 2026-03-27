import logging
from pathlib import Path

import openai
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

    progress = st.progress(0, text="Running evaluation...")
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
            progress.progress(
                (i + 1) / len(questions),
                text=f"Evaluated {i + 1}/{len(questions)} questions...",
            )
    except openai.AuthenticationError:
        st.error("Invalid OpenAI API key. Check your .env file.")
        st.stop()
    except openai.RateLimitError:
        st.error("Rate limit reached. Wait a moment and try again.")
        st.stop()
    except openai.APIError as exc:
        st.error(f"OpenAI API error: {exc}")
        st.stop()

    progress.progress(1.0, text="Scoring with RAGAS...")

    try:
        scores_df = score_results(samples)
    except Exception as exc:
        st.error(f"RAGAS scoring failed: {exc}")
        st.stop()

    progress.empty()

    avg_faithfulness = scores_df["faithfulness"].mean()
    avg_relevancy = scores_df["answer_relevancy"].mean()

    st.markdown("### Results")
    col1, col2 = st.columns(2)
    col1.metric(
        "Avg Faithfulness",
        f"{avg_faithfulness:.2f}",
        help="Are all claims in the answer supported by the retrieved context? (0-1, higher is better)",
    )
    col2.metric(
        "Avg Answer Relevancy",
        f"{avg_relevancy:.2f}",
        help="Does the answer address the question asked? (0-1, higher is better)",
    )

    display_df = scores_df[["user_input", "response", "faithfulness", "answer_relevancy"]].copy()
    display_df["response"] = display_df["response"].str[:80] + "..."
    display_df.columns = ["Question", "Answer (preview)", "Faithfulness", "Answer Relevancy"]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )
