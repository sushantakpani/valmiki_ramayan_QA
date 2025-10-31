"""
Ingest the Valmiki Ramayana PDF into a vector store for retrieval-augmented QA.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import IngestionConfig


def ensure_clean_persist_dir(persist_dir: Path) -> None:
    """Remove existing persisted state to avoid mixing stale embeddings."""
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)


def ingest_pdf(config: IngestionConfig = IngestionConfig()) -> None:
    """Load the PDF, chunk it, embed, and persist to Chroma."""
    if not config.source_pdf.exists():
        raise FileNotFoundError(f"PDF not found at {config.source_pdf}")

    ensure_clean_persist_dir(config.persist_directory)

    loader = PyPDFLoader(str(config.source_pdf))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            "।",  # danda punctuation used in Sanskrit transliterations
            ". ",
            " ",
            "",
        ],
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name=config.embedding_model)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(config.persist_directory),
        collection_name=config.collection_name,
    )

    print(
        f"Ingestion complete. Persisted {len(chunks)} chunks to "
        f"{config.persist_directory} (collection: {config.collection_name})."
    )


if __name__ == "__main__":
    ingest_pdf()
