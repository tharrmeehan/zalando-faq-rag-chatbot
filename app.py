import logging
from pathlib import Path

import openai
import streamlit as st
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_classic.retrievers.document_compressors import EmbeddingsFilter
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from chain import build_rag_chain
from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, LLM_MODEL, RETRIEVER_K
from ingestion import chunk_documents, load_all_pdfs
from vectorstore import get_retriever, load_vectorstore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LOGO_PATH = Path(__file__).parent / "figures" / "Zalando_201x_logo.svg.png"

st.set_page_config(page_title="Zalando FAQ Chatbot", page_icon="🟠")

# Zalando brand styling
st.markdown(
    """
    <style>
    /* Zalando orange accent on chat input focus */
    .stChatInput textarea:focus {
        border-color: #FF6900 !important;
        box-shadow: 0 0 0 1px #FF6900 !important;
    }

    /* Orange expander header */
    details summary span {
        color: #FF6900 !important;
    }

    /* Accent links in orange */
    a {
        color: #FF6900 !important;
    }

    /* Thin orange divider under the header block */
    .zalando-header-divider {
        border: none;
        border-top: 3px solid #FF6900;
        margin: 0.25rem 0 1.25rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header: logo + title
col_logo, col_title = st.columns([1, 4], vertical_alignment="center")
with col_logo:
    st.image(str(LOGO_PATH), width=110)
with col_title:
    st.markdown("## FAQ Chatbot")
    st.caption(
        "Ask me anything about Zalando — shipping, returns, payments, sizing, and more."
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

    # Load the same chunks used during ingestion to build the BM25 keyword index
    data_dir = str(Path(__file__).parent / "data")
    try:
        raw_docs = load_all_pdfs(data_dir)
    except FileNotFoundError:
        st.error(
            "PDF files not found. Run `python convert.py` then `python ingestion.py` first."
        )
        st.stop()
    chunks = chunk_documents(raw_docs, CHUNK_SIZE, CHUNK_OVERLAP)

    # Semantic retriever (ChromaDB dense search)
    semantic_retriever = get_retriever(vectorstore, k=RETRIEVER_K)

    # Keyword retriever (BM25 term-frequency search)
    bm25_retriever = BM25Retriever.from_documents(chunks, k=RETRIEVER_K)

    # Ensemble: 50% semantic + 50% BM25, merged via Reciprocal Rank Fusion
    ensemble_retriever = EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )

    # MultiQueryRetriever generates rephrased queries to improve recall further
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=ensemble_retriever, llm=llm
    )

    # Filter out candidates with low semantic similarity to the original query
    embeddings_filter = EmbeddingsFilter(
        embeddings=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        similarity_threshold=0.50,
    )
    retriever = ContextualCompressionRetriever(
        base_compressor=embeddings_filter,
        base_retriever=multi_query_retriever,
    )
    return build_rag_chain(retriever)


def display_sources(sources: list) -> None:
    """Render retrieved source documents in a collapsible expander.

    Args:
        sources: List of Document objects with metadata.
    """
    if not sources:
        return
    with st.expander("Sources"):
        seen = set()
        for doc in sources:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            key = (source, page)
            if key not in seen:
                seen.add(key)
                st.caption(f"📄 {source} — page {page}")


# Initialise chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Replay chat history on rerender
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            display_sources(message["sources"])

# Handle new user input
if user_input := st.chat_input("Ask a question about Zalando..."):
    # Display and store user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                chain = load_chain()
                result = chain.invoke({"question": user_input})
                answer = result["answer"]
                sources = result["sources"]
            except openai.AuthenticationError:
                answer = "Please check your OPENAI_API_KEY in the .env file."
                sources = []
                logger.error("OpenAI AuthenticationError")
                st.error(answer)
            except openai.RateLimitError:
                answer = "Rate limit reached. Please wait a moment and try again."
                sources = []
                logger.error("OpenAI RateLimitError")
                st.error(answer)
            except openai.APIError as exc:
                answer = f"An API error occurred: {exc}"
                sources = []
                logger.error("OpenAI APIError: %s", exc)
                st.error(answer)
            else:
                st.markdown(answer)
                display_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
