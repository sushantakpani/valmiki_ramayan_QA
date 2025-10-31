from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class IngestionConfig:
    """Options used during document ingestion and embedding."""

    source_pdf: Path = Path("data/raw/Valmiki Ramayana Volume 1 and 2 (Gita Press).pdf")
    persist_directory: Path = Path("storage/chroma")
    chunk_size: int = 1200
    chunk_overlap: int = 200
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    collection_name: str = "valmiki_ramayan"


@dataclass(frozen=True)
class QAPipelineConfig:
    """Runtime settings for the RAG question answering pipeline."""

    persist_directory: Path = IngestionConfig.persist_directory
    collection_name: str = IngestionConfig.collection_name
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: Optional[int] = 512
    system_prompt: str = (
        "You are a knowledgeable assistant answering questions about Valmiki Ramayana. "
        "Use only the provided context excerpts from the book. "
        "If the answer is not present, say you do not know based on the book."
    )

