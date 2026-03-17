import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def load_pdf(path: str) -> list[Document]:
    """Load a single PDF file into a list of Documents (one per page).

    Args:
        path: Absolute or relative path to the PDF file.

    Returns:
        List of Document objects with page_content and metadata.
    """
    loader = PyPDFLoader(path)
    return loader.load()


def load_all_pdfs(data_dir: str) -> list[Document]:
    """Load all PDF files from a directory.

    Args:
        data_dir: Path to the directory containing PDF files.

    Returns:
        List of Documents from all PDFs combined.

    Raises:
        FileNotFoundError: If data_dir does not exist or contains no PDFs.
            Run convert.py first to generate PDFs.
    """
    dir_path = Path(data_dir)
    if not dir_path.exists():
        raise FileNotFoundError(
            f"Directory '{data_dir}' does not exist. Run convert.py first."
        )

    pdf_files = list(dir_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{data_dir}'. Run convert.py first."
        )

    docs: list[Document] = []
    for pdf_path in pdf_files:
        logger.info("Loading %s", pdf_path.name)
        docs.extend(load_pdf(str(pdf_path)))

    logger.info("Loaded %d pages from %d PDF(s).", len(docs), len(pdf_files))
    return docs


def chunk_documents(
    docs: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split documents into smaller chunks for embedding.

    Args:
        docs: List of Documents to split.
        chunk_size: Maximum character length of each chunk.
        chunk_overlap: Number of characters to overlap between consecutive chunks.

    Returns:
        List of chunked Document objects with original metadata preserved.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split into %d chunks.", len(chunks))
    return chunks


if __name__ == "__main__":
    import config
    from vectorstore import create_vectorstore

    logging.basicConfig(level=logging.INFO)
    data_dir = str(Path(__file__).parent / "data")
    docs = load_all_pdfs(data_dir)
    chunks = chunk_documents(docs, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    create_vectorstore(chunks)
    logger.info("Vector store built successfully.")
