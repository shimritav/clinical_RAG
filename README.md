# Clinical RAG CLI System

A production-grade, modular CLI medical RAG application with hybrid retrieval (dense + BM25 + metadata filters + cross-encoder reranker).

## Features

- **Hybrid Retrieval**: Combines dense embeddings (FAISS), sparse retrieval (BM25), and cross-encoder reranking
- **Multi-Modal Parsing**: Handles lab reports, patient intake forms, and lab protocols
- **Intelligent Routing**: LangChain-based agent routing for different query types
- **Table QA**: LlamaIndex integration for lab value analysis and trends
- **Medical Summarization**: Context-aware medical summaries with anchored facts
- **Comprehensive Evaluation**: Ragas metrics + custom medical accuracy metrics

## Quick Start

```bash
# Setup environment
make setup

# Ingest patient data
make ingest data/P001/

# Query the system
python -m src.cli.main "What are my latest LDL levels?"
python -m src.cli.main --patient-id P001 "Summarize cardiovascular status"
python -m src.cli.main --force-agent table_qa "Show lipid panel trend (6 months)"

# Run evaluation
python eval/runner.py --test-file eval/test_queries.jsonl --output eval/results.json
```

## Architecture

- **Modular Design**: Easy to swap components (embedding models, rerankers, LLMs)
- **Hybrid Retrieval**: Combines semantic and keyword search with intelligent reranking
- **Agent Routing**: Intent detection and specialized agent selection
- **Stable Anchoring**: Consistent chunk identification across documents

## Requirements

- Python 3.9+
- OpenAI API key (set `OPENAI_API_KEY` environment variable)
- PDF processing capabilities (pdfplumber, optional: camelot/tabula)

## Configuration

See `config/default.yaml` for model configurations, thresholds, and paths. Secrets are read from environment variables.

