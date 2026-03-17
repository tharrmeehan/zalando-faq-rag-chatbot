from pathlib import Path

import pytest
from langchain_core.documents import Document

from ingestion import chunk_documents, load_all_pdfs


def test_chunk_documents_splits_long_text():
    """chunk_documents splits text longer than chunk_size into multiple chunks."""
    # Use real words so RecursiveCharacterTextSplitter has natural split points.
    sentence = "This is a Zalando FAQ answer about returns and refunds. "
    docs = [Document(page_content=sentence * 45, metadata={"source": "test.pdf"})]
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 1


def test_chunk_documents_preserves_metadata():
    """chunk_documents carries source metadata through to every chunk."""
    docs = [Document(page_content="hello world " * 10, metadata={"source": "faq.pdf", "page": 2})]
    chunks = chunk_documents(docs, chunk_size=50, chunk_overlap=10)
    for chunk in chunks:
        assert chunk.metadata.get("source") == "faq.pdf"


def test_chunk_documents_short_text_is_single_chunk():
    """chunk_documents returns a single chunk when text is shorter than chunk_size."""
    docs = [Document(page_content="short text", metadata={})]
    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) == 1


def test_load_all_pdfs_raises_on_missing_dir(tmp_path):
    """load_all_pdfs raises FileNotFoundError when data_dir does not exist."""
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="convert.py"):
        load_all_pdfs(str(missing))


def test_load_all_pdfs_raises_on_empty_dir(tmp_path):
    """load_all_pdfs raises FileNotFoundError when data_dir has no PDFs."""
    with pytest.raises(FileNotFoundError, match="convert.py"):
        load_all_pdfs(str(tmp_path))
