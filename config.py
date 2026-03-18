import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY is not set. Create a .env file with: OPENAI_API_KEY=sk-..."
    )

EMBEDDING_MODEL: str = "text-embedding-3-small"
LLM_MODEL: str = "gpt-3.5-turbo"
CHROMA_PERSIST_DIR: str = str(Path(__file__).parent / "chroma_db")
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200
RETRIEVER_K: int = 5
