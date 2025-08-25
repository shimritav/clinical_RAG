# Clinical RAG System - Project Structure

## Overview
This document describes the complete structure of the Clinical RAG CLI System, a production-grade medical document retrieval and analysis application.

## Directory Structure

```
final_project/
├── README.md                           # Main project documentation
├── PROJECT_STRUCTURE.md                # This file - detailed structure
├── Makefile                           # Build and automation commands
├── requirements.txt                    # Python dependencies
├── config/
│   └── default.yaml                   # Main configuration file
├── src/                               # Main source code
│   ├── __init__.py                    # Package initialization
│   ├── models/                        # Data models and exceptions
│   │   ├── __init__.py
│   │   ├── metadata.py                # Pydantic metadata models
│   │   └── exceptions.py              # Custom exception classes
│   ├── config/                        # Configuration management
│   │   ├── __init__.py
│   │   └── manager.py                 # YAML config loader and validator
│   ├── parsing/                       # Document parsing and chunking
│   │   ├── __init__.py
│   │   ├── pdf_parser.py              # PDF parsing with table extraction
│   │   └── chunker.py                 # Intelligent document chunking
│   ├── retrieval/                     # Hybrid retrieval system
│   │   ├── __init__.py
│   │   └── hybrid_retriever.py        # Dense + BM25 + reranking
│   ├── agents/                        # Intelligent agent system
│   │   ├── __init__.py
│   │   └── router.py                  # Query routing and agent selection
│   ├── integration/                   # External system bridges
│   │   ├── __init__.py
│   │   └── integration_bridge.py      # LlamaIndex TableQA integration
│   ├── cli/                           # Command-line interfaces
│   │   ├── __init__.py
│   │   ├── main.py                    # Main query CLI
│   │   └── ingest.py                  # Document ingestion CLI
│   └── setup/                         # System initialization
│       ├── __init__.py
│       └── initialize.py              # Directory creation and setup
├── data/                              # Document storage (created by setup)
│   ├── protocols/                     # Lab protocols and reference ranges
│   ├── P001/                          # Patient 001 documents
│   ├── P002/                          # Patient 002 documents
│   └── P003/                          # Patient 003 documents
├── storage/                           # Index storage (created by setup)
│   ├── chunks_metadata.json           # Chunk metadata
│   ├── vector_index.faiss             # FAISS vector index
│   ├── bm25_index.pkl                 # BM25 sparse index
│   └── config.json                    # Index configuration
├── output/                            # Query outputs (created by setup)
│   ├── retrieved_chunks.txt           # Stage 1: Retrieved chunks
│   ├── filtered_chunks.txt            # Stage 2: Filtered chunks
│   └── reranked_chunks.txt            # Stage 3: Final reranked chunks
├── tests/                             # Test suite (created by setup)
│   ├── conftest.py                    # Test configuration
│   ├── unit/                          # Unit tests
│   │   └── test_config.py             # Configuration tests
│   └── integration/                   # Integration tests
│       └── test_cli.py                # CLI integration tests
├── eval/                              # Evaluation framework (created by setup)
│   ├── test_queries.jsonl             # Sample test queries
│   └── runner.py                      # Evaluation runner
├── logs/                              # System logs (created by setup)
└── docs/                              # Documentation (created by setup)
```

## Module Descriptions

### Core Models (`src/models/`)
- **`metadata.py`**: Pydantic models for document chunks, retrieval results, and query analysis
- **`exceptions.py`**: Custom exception hierarchy for transparent error handling

### Configuration (`src/config/`)
- **`manager.py`**: Loads YAML configuration, validates settings, and manages environment variables

### Document Processing (`src/parsing/`)
- **`pdf_parser.py`**: PDF parsing with table extraction using pdfplumber + optional camelot/tabula
- **`chunker.py`**: Intelligent document chunking with medical context awareness

### Retrieval System (`src/retrieval/`)
- **`hybrid_retriever.py`**: Combines dense embeddings (FAISS), sparse retrieval (BM25), and cross-encoder reranking

### Agent System (`src/agents/`)
- **`router.py`**: Intelligent query routing with intent detection and agent selection

### External Integrations (`src/integration/`)
- **`integration_bridge.py`**: Bridge to LlamaIndex for TableQA functionality

### Command Line (`src/cli/`)
- **`main.py`**: Main query interface with agent orchestration
- **`ingest.py`**: Document ingestion and indexing interface

### System Setup (`src/setup/`)
- **`initialize.py`**: Creates directory structure, sample data, and configuration files

## Key Features

### 1. Hybrid Retrieval
- **Dense**: sentence-transformers + FAISS for semantic search
- **Sparse**: rank-bm25 for keyword matching
- **Reranking**: cross-encoder for final result ordering

### 2. Intelligent Routing
- **Intent Detection**: Classifies queries (lab_value, summary, fact_lookup, etc.)
- **Agent Selection**: Routes to appropriate specialized agents
- **Orchestration**: Coordinates multiple agents for complex queries

### 3. Medical Context Awareness
- **Stable Anchoring**: Consistent chunk identification across documents
- **Metadata Schema**: Rich medical metadata (patient_id, panel_name, section_type)
- **Table QA**: Specialized handling for lab results and trends

### 4. Modular Architecture
- **Component Swapping**: Easy to replace embedding models, rerankers, LLMs
- **Configuration Driven**: YAML-based configuration with environment variable support
- **Clean Interfaces**: Well-defined boundaries between components

## Configuration

### Main Config (`config/default.yaml`)
```yaml
openai:
  api_key_env: "OPENAI_API_KEY"
  model: "gpt-4o-mini"
  temperature: 0

retrieval:
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  reranker_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  chunk_size: 512
  final_contexts: 6

scoring:
  bm25_weight: 0.6
  embedding_weight: 0.4
```

### Environment Variables
- `OPENAI_API_KEY`: Required OpenAI API key
- `CONFIG_PATH`: Optional custom configuration file

## Usage Examples

### Setup
```bash
make setup                    # Initialize system
make install                  # Install dependencies
```

### Document Ingestion
```bash
make ingest PATIENT_DIR=data/P001/    # Ingest patient documents
python -m src.cli.ingest --all-data data/  # Ingest all data
```

### Querying
```bash
python -m src.cli.main "What are my latest LDL levels?"
python -m src.cli.main --patient-id P001 "Summarize cardiovascular status"
python -m src.cli.main --force-agent table_qa "Show lipid panel trend (6 months)"
```

### Evaluation
```bash
python eval/runner.py --test-file eval/test_queries.jsonl --output eval/results.json
```

## Development

### Testing
```bash
make test                    # Run all tests
make lint                    # Code linting
make format                  # Code formatting
```

### Adding New Components
1. Create module in appropriate package
2. Add to package `__init__.py`
3. Update configuration if needed
4. Add tests
5. Update documentation

### Extending Agents
1. Create new agent class
2. Add to router configuration
3. Implement agent interface
4. Add routing logic
5. Test with sample queries

## Performance Targets

### Evaluation Metrics
- **Context Precision**: ≥0.75
- **Context Recall**: ≥0.70
- **Faithfulness**: ≥0.90
- **Table QA Accuracy**: ≥0.95
- **Unit Consistency**: ≥0.98

### System Requirements
- **Python**: 3.9+
- **Memory**: 8GB+ for large document collections
- **Storage**: SSD recommended for FAISS indices
- **GPU**: Optional for FAISS-GPU acceleration

## Security Considerations

- **API Keys**: Stored in environment variables, never in code
- **Data Privacy**: Patient data should be properly secured
- **Access Control**: Implement appropriate access controls for production
- **Audit Logging**: Log all queries and access patterns

## Production Deployment

### Scaling
- **Horizontal**: Multiple instances with shared storage
- **Vertical**: Larger instances for memory-intensive operations
- **Caching**: Redis for frequently accessed data

### Monitoring
- **Health Checks**: System status and component health
- **Metrics**: Query latency, retrieval quality, error rates
- **Logging**: Structured logging for debugging and audit

### Backup
- **Indices**: Regular backup of FAISS and BM25 indices
- **Metadata**: Backup of chunk metadata and configuration
- **Documents**: Secure backup of source documents


