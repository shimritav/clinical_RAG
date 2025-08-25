# Clinical RAG System - Quick Start Guide

## Prerequisites

- Python 3.9 or higher
- OpenAI API key
- 8GB+ RAM recommended
- SSD storage recommended

## Installation

### 1. Clone and Setup
```bash
git clone <repository-url>
cd final_project
make setup
```

### 2. Install Dependencies
```bash
make install
```

### 3. Set Environment Variables
```bash
# Copy the template and fill in your API key
cp .env.template .env

# Edit .env file with your OpenAI API key
OPENAI_API_KEY=your_actual_api_key_here
```

## Quick Start

### 1. Initialize System
```bash
make setup
```
This creates:
- Directory structure
- Sample data placeholders
- Configuration files
- Test framework

### 2. Add Your Documents
Place your PDF documents in the appropriate directories:
```
data/
├── protocols/
│   ├── lab_protocols.pdf
│   └── reference_ranges.pdf
├── P001/
│   ├── lab_report_P001.pdf
│   └── intake_P001.pdf
└── P002/
    ├── lab_report_P002.pdf
    └── intake_P002.pdf
```

### 3. Ingest Documents
```bash
# Ingest all data
make ingest data/

# Or ingest specific patient
make ingest PATIENT_DIR=data/P001/
```

### 4. Query the System
```bash
# Basic query
python -m src.cli.main "What are my latest LDL levels?"

# Patient-specific query
python -m src.cli.main --patient-id P001 "Summarize cardiovascular status"

# Force specific agent
python -m src.cli.main --force-agent table_qa "Show lipid panel trend (6 months)"
```

## Example Workflows

### Lab Value Analysis
```bash
# Query specific lab values
python -m src.cli.main "What is my current hemoglobin level?"

# Get trends over time
python -m src.cli.main "Show my cholesterol trends over the last 6 months"

# Compare with reference ranges
python -m src.cli.main "Which of my lab values are outside normal ranges?"
```

### Patient Summary
```bash
# Get comprehensive summary
python -m src.cli.main --patient-id P001 "Provide a complete health summary"

# Focus on specific area
python -m src.cli.main --patient-id P001 "Summarize my cardiovascular health"
```

### Reference Information
```bash
# Get protocol information
python -m src.cli.main "What are the normal ranges for thyroid tests?"

# Unit conversions
python -m src.cli.main "Convert 180 mg/dL glucose to mmol/L"
```

## Configuration

### Main Configuration (`config/default.yaml`)
The system is pre-configured with optimal settings, but you can customize:

```yaml
openai:
  model: "gpt-4o-mini"        # Change to gpt-4 for better quality
  temperature: 0               # Lower = more consistent

retrieval:
  final_contexts: 6           # Number of final results
  chunk_size: 512             # Document chunk size
```

### Environment Variables
```bash
# Required
OPENAI_API_KEY=your_key_here

# Optional
CONFIG_PATH=config/custom.yaml
```

## Troubleshooting

### Common Issues

#### 1. "OpenAI API key not set"
```bash
# Check your .env file
cat .env

# Or set directly in shell
export OPENAI_API_KEY=your_key_here
```

#### 2. "No relevant information found"
- Ensure documents are ingested: `make ingest data/`
- Check document format (PDF required)
- Verify patient ID matches directory names

#### 3. "TableQA not available"
- Install LlamaIndex: `pip install llama-index`
- Check if tables were extracted during parsing

#### 4. Memory Issues
- Reduce `chunk_size` in config
- Use smaller embedding model
- Process fewer documents at once

### Debug Mode
```bash
# Show system information
python -m src.cli.main --info

# Check ingestion status
python -m src.cli.ingest --stats
```

## Advanced Usage

### Custom Agents
The system supports custom agent development:
1. Create agent class in `src/agents/`
2. Add to router configuration
3. Implement agent interface
4. Test with sample queries

### Evaluation
```bash
# Run evaluation suite
python eval/runner.py --test-file eval/test_queries.jsonl --output eval/results.json

# Custom test queries
python eval/runner.py --test-file my_queries.jsonl --output my_results.json
```

### Batch Processing
```bash
# Process multiple patients
for patient in P001 P002 P003; do
    make ingest PATIENT_DIR=data/$patient/
done
```

## Performance Tips

### For Large Document Collections
- Use SSD storage for FAISS indices
- Increase memory allocation
- Process documents in batches
- Use GPU acceleration if available

### For Production Use
- Implement proper logging
- Add health checks
- Monitor memory usage
- Set up automated backups

## Support

### Documentation
- `README.md` - Main project overview
- `PROJECT_STRUCTURE.md` - Detailed architecture
- `QUICKSTART.md` - This guide

### Testing
```bash
# Run all tests
make test

# Run specific test categories
pytest tests/unit/
pytest tests/integration/
```

### Development
```bash
# Code formatting
make format

# Linting
make lint

# Clean system
make clean
```

## Next Steps

1. **Customize Configuration**: Modify `config/default.yaml` for your needs
2. **Add More Documents**: Ingest additional patient data and protocols
3. **Extend Agents**: Develop custom agents for specific use cases
4. **Evaluate Performance**: Run evaluation suite and optimize
5. **Deploy Production**: Set up monitoring, logging, and scaling

## Getting Help

- Check the troubleshooting section above
- Review error messages in output files
- Check system logs in `logs/` directory
- Verify configuration settings
- Ensure all dependencies are installed

Happy querying! 🏥📊


