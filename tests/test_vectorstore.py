from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from vectorstore import get_retriever, load_vectorstore


def test_load_vectorstore_raises_if_dir_missing(tmp_path):
    """load_vectorstore raises FileNotFoundError when chroma_db/ does not exist."""
    missing = str(tmp_path / "nonexistent_chroma")
    with patch("vectorstore.CHROMA_PERSIST_DIR", missing):
        with pytest.raises(FileNotFoundError, match="ingestion.py"):
            load_vectorstore()


def test_load_vectorstore_raises_if_dir_empty(tmp_path):
    """load_vectorstore raises FileNotFoundError when chroma_db/ is empty."""
    empty_dir = str(tmp_path)
    with patch("vectorstore.CHROMA_PERSIST_DIR", empty_dir):
        with pytest.raises(FileNotFoundError, match="ingestion.py"):
            load_vectorstore()


def test_get_retriever_uses_k_parameter():
    """get_retriever passes k to the vectorstore as_retriever call."""
    mock_vs = MagicMock()
    mock_retriever = MagicMock()
    mock_vs.as_retriever.return_value = mock_retriever

    result = get_retriever(mock_vs, k=3)

    mock_vs.as_retriever.assert_called_once_with(search_kwargs={"k": 3})
    assert result is mock_retriever
