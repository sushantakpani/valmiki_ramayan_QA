# Valmiki Ramayan QA (RAG)
# By Sushanta Kumar Pani

Retrieval-augmented generation (RAG) question answering pipeline for the *Valmiki Ramayana* (Gita Press edition). The project ingests the supplied PDF, builds embeddings with `sentence-transformers`, stores them in a persistent Chroma vector store, and exposes a simple CLI to pose questions answered via an LLM (default: OpenAI's GPT-4o-mini).

## Project Structure

- `data/raw/` — input PDF.
- `src/ingest.py` — converts the PDF into chunked embeddings stored in `storage/chroma/`.
- `src/qa_pipeline.py` — loads the vector store and runs retrieval-augmented QA queries.
- `storage/` — persisted Chroma database created at runtime (ignored by git).

## Setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set `OPENAI_API_KEY` (or point the pipeline to a different LLM).

## Ingest the Corpus

The ingestion script cleans the previous vector store (if any), loads the PDF, chunks the text, embeds each chunk, and persists the results.

```bash
python -m src.ingest
```

## Ask Questions

After ingestion, use the CLI helper to pose questions:

```bash
python -m src.qa_pipeline "What is the lineage of Lord Rama?"
```

The script prints the synthesized answer along with short snippets (and page references when available) used as supporting context.

## Streamlit Interface

Launch an interactive UI for asking questions and browsing supporting excerpts:

```bash
streamlit run app/streamlit_app.py
```

Make sure your `OPENAI_API_KEY` is available in the environment before starting Streamlit.

## Customisation

- Update `src/config.py` to tweak chunk sizes, embedding model, LLM choice, or prompt wording.
- Swap in a different LLM by editing `QAPipelineConfig` in `config.py` and ensuring the necessary client library is installed.
- Extend `qa_pipeline.py` to expose a REST API or chat UI as needed.
