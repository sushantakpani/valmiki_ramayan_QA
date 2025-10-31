"""
Simple retrieval-augmented QA pipeline targeting the Valmiki Ramayana corpus.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from .config import IngestionConfig, QAPipelineConfig


@dataclass
class QAResult:
    answer: str
    context: List[Document]


def _format_context(docs: List[Document]) -> str:
    """Join the retrieved documents into a prompt-ready string."""
    segments = []
    for doc in docs:
        metadata = doc.metadata
        source = metadata.get("source", "unknown source")
        page = metadata.get("page")
        header = f"Source: {source}"
        if page is not None:
            header += f" (page {page})"
        segments.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n".join(segments)


class RAGQAPipeline:
    """High-level helper that wires together retrieval and generation."""

    def __init__(self, config: QAPipelineConfig = QAPipelineConfig()):
        if not os.getenv("OPENAI_API_KEY"):
            raise EnvironmentError(
                "OPENAI_API_KEY not set. Provide an API key in your environment or .env file."
            )

        self.config = config
        self._vector_store = self._load_vector_store()
        self._retriever = self._vector_store.as_retriever(search_kwargs={"k": 4})
        self._prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    f"{self.config.system_prompt}\n\nContext:\n{{context}}",
                ),
                ("human", "{question}"),
            ]
        )
        self._llm = ChatOpenAI(
            model=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

    def _load_vector_store(self) -> Chroma:
        ingestion_config = IngestionConfig()
        embedding = HuggingFaceEmbeddings(model_name=ingestion_config.embedding_model)
        return Chroma(
            persist_directory=str(self.config.persist_directory),
            collection_name=self.config.collection_name,
            embedding_function=embedding,
        )

    def invoke(self, question: str) -> QAResult:
        docs = self._retriever.invoke(question)
        context_text = _format_context(docs)
        messages = self._prompt.format(context=context_text, question=question)
        response = self._llm.invoke(messages)
        answer = response.content.strip()
        return QAResult(answer=answer, context=docs)


def answer_question(question: str) -> QAResult:
    pipeline = RAGQAPipeline()
    return pipeline.invoke(question)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Ask a question about the Valmiki Ramayana using RAG."
    )
    parser.add_argument("question", type=str, help="The question to answer.")
    args = parser.parse_args()

    result = answer_question(args.question)
    print("\nAnswer:\n-------")
    print(result.answer)
    print("\nContext snippets:")
    for doc in result.context:
        metadata = doc.metadata
        source = metadata.get("source", "unknown source")
        page = metadata.get("page")
        header = f"{source}"
        if page is not None:
            header += f" (page {page})"
        print(f"- {header}")
        print(doc.page_content[:400].strip())
        print()
