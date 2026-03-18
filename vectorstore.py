import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore

from config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL, RETRIEVER_K

logger = logging.getLogger(__name__)

try:
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    USE_CHROMA = True
except ImportError:
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings

    USE_CHROMA = False
    logger.warning("ChromaDB not available, falling back to FAISS.")


def _get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def create_vectorstore(docs: list[Document]) -> VectorStore:
    """Embed documents and persist them to the vector store.

    Args:
        docs: Chunked Documents to embed and store.

    Returns:
        The created VectorStore instance.
    """
    persist_path = Path(CHROMA_PERSIST_DIR)
    if persist_path.exists() and any(persist_path.iterdir()):
        logger.warning(
            "Vector store already exists at '%s'. Delete it first to avoid duplicates.",
            CHROMA_PERSIST_DIR,
        )

    embeddings = _get_embeddings()
    if USE_CHROMA:
        vs = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        logger.info("ChromaDB vector store persisted to %s", CHROMA_PERSIST_DIR)
    else:
        vs = FAISS.from_documents(documents=docs, embedding=embeddings)
        vs.save_local(CHROMA_PERSIST_DIR)
        logger.info("FAISS vector store saved to %s", CHROMA_PERSIST_DIR)
    return vs


def load_vectorstore() -> VectorStore:
    """Load the persisted vector store from disk.

    Returns:
        The loaded VectorStore instance.

    Raises:
        FileNotFoundError: If the vector store directory does not exist or is empty.
            Run ingestion.py first to build it.
    """
    persist_path = Path(CHROMA_PERSIST_DIR)
    if not persist_path.exists() or not any(persist_path.iterdir()):
        raise FileNotFoundError(
            f"Vector store not found at '{CHROMA_PERSIST_DIR}'. "
            "Run ingestion.py first to build it."
        )

    embeddings = _get_embeddings()
    if USE_CHROMA:
        vs = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embeddings,
        )
    else:
        vs = FAISS.load_local(
            CHROMA_PERSIST_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    logger.info("Vector store loaded from %s", CHROMA_PERSIST_DIR)
    return vs


def get_retriever(vectorstore: VectorStore, k: int = RETRIEVER_K) -> BaseRetriever:
    """Create a retriever from a vector store.

    Args:
        vectorstore: The VectorStore to wrap.
        k: Number of documents to retrieve per query. Defaults to RETRIEVER_K.

    Returns:
        A BaseRetriever configured to return the top-k results.
    """
    return vectorstore.as_retriever(search_kwargs={"k": k})
