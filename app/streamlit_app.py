"""
Streamlit interface for the Valmiki Ramayana RAG QA pipeline.
"""

from __future__ import annotations

import textwrap
from typing import Optional

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.qa_pipeline import RAGQAPipeline, QAResult


@st.cache_resource(show_spinner=False)
def load_pipeline() -> Optional[RAGQAPipeline]:
    """Instantiate and cache the QA pipeline."""
    try:
        return RAGQAPipeline()
    except EnvironmentError as exc:
        st.error(str(exc))
    except Exception as exc:  # broad guard to surface issues in the UI
        st.exception(exc)
    return None


def render_context(result: QAResult) -> None:
    """Display the supporting context snippets for the answer."""
    st.subheader("Context Excerpts")
    if not result.context:
        st.write("No supporting context returned.")
        return

    for idx, doc in enumerate(result.context, start=1):
        metadata = doc.metadata or {}
        source = metadata.get("source", "Unknown source")
        page = metadata.get("page")
        title = f"Excerpt {idx}: {source}"
        if page is not None:
            title += f" (page {page})"

        snippet = textwrap.shorten(doc.page_content.strip(), width=400, placeholder="…")
        with st.expander(title, expanded=False):
            st.write(snippet)


def main() -> None:
    st.set_page_config(page_title="Valmiki Ramayana QA", layout="wide")
    st.title("Valmiki Ramayana Question Answering")
    st.caption(
        "Ask a question about the Valmiki Ramayana. Answers are generated using a "
        "retrieval-augmented workflow over the supplied PDF."
    )

    with st.sidebar:
        st.header("Instructions")
        st.markdown(
            "- Run `python -m src.ingest` after updating the PDF or chunk settings.\n"
            "- Ensure `OPENAI_API_KEY` is set (see `.env.example`).\n"
            "- Questions are answered using the top retrieved passages from the book."
        )

    pipeline = load_pipeline()
    if pipeline is None:
        st.stop()

    question = st.text_area(
        "Enter your question", placeholder="e.g. What is the lineage of Lord Rama?"
    )
    submit = st.button("Get Answer", use_container_width=True)

    if submit:
        if not question.strip():
            st.warning("Please enter a question.")
            st.stop()

        with st.spinner("Generating answer..."):
            try:
                result = pipeline.invoke(question.strip())
            except Exception as exc:
                st.error("Failed to generate an answer.")
                st.exception(exc)
                st.stop()

        st.success("Answer")
        st.write(result.answer)
        render_context(result)


if __name__ == "__main__":
    main()
