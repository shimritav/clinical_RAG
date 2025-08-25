"""Setup initialization for the Clinical RAG system."""

import os
import shutil
from pathlib import Path
from typing import Dict, Any


class SystemInitializer:
    """Initializes the Clinical RAG system with required directories and sample data."""
    
    def __init__(self):
        """Initialize the system initializer."""
        self.base_dir = Path.cwd()
    
    def initialize_system(self) -> None:
        """Initialize the complete system."""
        print("Initializing Clinical RAG System...")
        
        try:
            # Create directory structure
            self._create_directories()
            
            # Create sample data structure
            self._create_sample_data_structure()
            
            # Create sample configuration
            self._create_sample_config()
            
            # Create sample test files
            self._create_sample_tests()
            
            print("System initialization completed successfully!")
            print("\nNext steps:")
            print("1. Set your OPENAI_API_KEY environment variable")
            print("2. Place your PDF documents in the data/ directory")
            print("3. Run: make ingest data/P001/")
            print("4. Run: python -m src.cli.main 'What are my latest LDL levels?'")
            
        except Exception as e:
            print(f"Error during initialization: {e}")
            raise
    
    def _create_directories(self) -> None:
        """Create the required directory structure."""
        print("Creating directory structure...")
        
        directories = [
            "data",
            "data/protocols",
            "data/P001",
            "storage",
            "output",
            "logs",
            "tests",
            "tests/unit",
            "tests/integration",
            "eval",
            "docs"
        ]
        
        for directory in directories:
            dir_path = self.base_dir / directory
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"  Created: {directory}")
    
    def _create_sample_data_structure(self) -> None:
        """Create sample data structure with placeholder files."""
        print("Creating sample data structure...")
        
        # Create sample patient directory structure
        sample_patients = ["P001", "P002", "P003"]
        
        for patient in sample_patients:
            patient_dir = self.base_dir / "data" / patient
            patient_dir.mkdir(exist_ok=True)
            
            # Create placeholder files
            placeholder_files = [
                f"lab_report_{patient}.pdf",
                f"intake_{patient}.pdf"
            ]
            
            for filename in placeholder_files:
                file_path = patient_dir / filename
                if not file_path.exists():
                    self._create_placeholder_pdf(file_path, filename)
        
        # Create sample protocol files
        protocols_dir = self.base_dir / "data" / "protocols"
        protocol_files = [
            "lab_protocols.pdf",
            "reference_ranges.pdf",
            "normal_values.pdf"
        ]
        
        for filename in protocol_files:
            file_path = protocols_dir / filename
            if not file_path.exists():
                self._create_placeholder_pdf(file_path, filename)
    
    def _create_placeholder_pdf(self, file_path: Path, filename: str) -> None:
        """Create a placeholder PDF file with sample content."""
        try:
            # Try to create a simple PDF using reportlab if available
            try:
                from reportlab.pdfgen import canvas
                from reportlab.lib.pagesizes import letter
                
                c = canvas.Canvas(str(file_path), pagesize=letter)
                c.drawString(100, 750, f"Sample {filename}")
                c.drawString(100, 700, "This is a placeholder file for testing.")
                c.drawString(100, 650, "Replace with actual medical documents.")
                c.save()
                
            except ImportError:
                # Fallback: create a text file with .pdf extension
                with open(file_path, 'w') as f:
                    f.write(f"Sample {filename}\n")
                    f.write("This is a placeholder file for testing.\n")
                    f.write("Replace with actual medical documents.\n")
                
        except Exception as e:
            print(f"  Warning: Could not create {filename}: {e}")
    
    def _create_sample_config(self) -> None:
        """Create sample configuration files."""
        print("Creating sample configuration...")
        
        # Create .env template
        env_template = """# Clinical RAG System Environment Variables
# Copy this file to .env and fill in your actual values

# OpenAI API Key (required)
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Override default config
# CONFIG_PATH=config/custom.yaml
"""
        
        env_file = self.base_dir / ".env.template"
        with open(env_file, 'w') as f:
            f.write(env_template)
        
        # Create .gitignore
        gitignore_content = """# Clinical RAG System .gitignore

# Environment variables
.env

# Storage and output
storage/
output/
logs/

# Data files (keep structure, ignore content)
data/*/lab_report_*.pdf
data/*/intake_*.pdf
data/protocols/*.pdf

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
env/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Evaluation results
eval/results/
eval/logs/
"""
        
        gitignore_file = self.base_dir / ".gitignore"
        with open(gitignore_file, 'w') as f:
            f.write(gitignore_content)
    
    def _create_sample_tests(self) -> None:
        """Create sample test files."""
        print("Creating sample tests...")
        
        # Create test configuration
        test_config = """# Test configuration
import pytest
from pathlib import Path

# Test data paths
TEST_DATA_DIR = Path(__file__).parent / "test_data"
TEST_PDFS_DIR = TEST_DATA_DIR / "pdfs"
TEST_CONFIG_DIR = TEST_DATA_DIR / "config"

# Ensure test directories exist
TEST_DATA_DIR.mkdir(exist_ok=True)
TEST_PDFS_DIR.mkdir(exist_ok=True)
TEST_CONFIG_DIR.mkdir(exist_ok=True)
"""
        
        test_config_file = self.base_dir / "tests" / "conftest.py"
        with open(test_config_file, 'w') as f:
            f.write(test_config)
        
        # Create sample unit test
        sample_unit_test = '''"""Sample unit tests for Clinical RAG system."""

import pytest
from src.config.manager import ConfigManager


class TestConfigManager:
    """Test configuration manager functionality."""
    
    def test_config_loading(self):
        """Test that configuration loads correctly."""
        config = ConfigManager("config/default.yaml")
        assert config is not None
        assert config.get('openai') is not None
    
    def test_openai_config(self):
        """Test OpenAI configuration retrieval."""
        config = ConfigManager("config/default.yaml")
        openai_config = config.get_openai_config()
        assert 'api_key_env' in openai_config
        assert openai_config['api_key_env'] == "OPENAI_API_KEY"
'''
        
        sample_test_file = self.base_dir / "tests" / "unit" / "test_config.py"
        with open(sample_test_file, 'w') as f:
            f.write(sample_unit_test)
        
        # Create sample integration test
        sample_integration_test = '''"""Sample integration tests for Clinical RAG system."""

import pytest
from pathlib import Path
from src.cli.main import ClinicalRAGCLI


class TestCLIIntegration:
    """Test CLI integration functionality."""
    
    def test_cli_initialization(self):
        """Test CLI initialization."""
        # This test requires proper environment setup
        # In a real test environment, you'd mock the OpenAI API key
        pass
    
    def test_system_info(self):
        """Test system information retrieval."""
        # This test requires proper environment setup
        pass
'''
        
        sample_integration_file = self.base_dir / "tests" / "integration" / "test_cli.py"
        with open(sample_integration_file, 'w') as f:
            f.write(sample_integration_test)
    
    def create_evaluation_setup(self) -> None:
        """Create evaluation setup files."""
        print("Creating evaluation setup...")
        
        # Create sample test queries
        sample_queries = [
            {
                "query": "What are my latest LDL levels?",
                "expected_intent": "lab_value",
                "expected_agent": "table_qa",
                "patient_id": "P001"
            },
            {
                "query": "Summarize my cardiovascular status",
                "expected_intent": "summary",
                "expected_agent": "summary",
                "patient_id": "P001"
            },
            {
                "query": "What are the normal ranges for cholesterol?",
                "expected_intent": "normalization",
                "expected_agent": "normalize"
            }
        ]
        
        eval_dir = self.base_dir / "eval"
        
        # Create test queries file
        import json
        test_queries_file = eval_dir / "test_queries.jsonl"
        with open(test_queries_file, 'w') as f:
            for query in sample_queries:
                f.write(json.dumps(query) + '\n')
        
        # Create evaluation runner
        eval_runner = '''"""Evaluation runner for Clinical RAG system."""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

from src.cli.main import ClinicalRAGCLI


def load_test_queries(test_file: Path) -> List[Dict[str, Any]]:
    """Load test queries from JSONL file."""
    queries = []
    with open(test_file, 'r') as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


def run_evaluation(cli: ClinicalRAGCLI, queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Run evaluation on test queries."""
    results = []
    
    for i, query_data in enumerate(queries):
        print(f"Evaluating query {i+1}/{len(queries)}: {query_data['query']}")
        
        try:
            # Run query
            response = cli.run_query(
                query_data['query'],
                patient_id=query_data.get('patient_id')
            )
            
            # Store result
            result = {
                'query': query_data['query'],
                'expected_intent': query_data.get('expected_intent'),
                'expected_agent': query_data.get('expected_agent'),
                'patient_id': query_data.get('patient_id'),
                'response': response,
                'status': 'success'
            }
            
        except Exception as e:
            result = {
                'query': query_data['query'],
                'expected_intent': query_data.get('expected_intent'),
                'expected_agent': query_data.get('expected_agent'),
                'patient_id': query_data.get('patient_id'),
                'response': str(e),
                'status': 'error'
            }
        
        results.append(result)
    
    return results


def main():
    """Main evaluation entry point."""
    parser = argparse.ArgumentParser(description="Clinical RAG Evaluation Runner")
    parser.add_argument('--test-file', type=Path, default='eval/test_queries.jsonl',
                       help='Test queries file')
    parser.add_argument('--output', type=Path, default='eval/results.json',
                       help='Output results file')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                       help='Configuration file')
    
    args = parser.parse_args()
    
    try:
        # Initialize CLI
        cli = ClinicalRAGCLI(args.config)
        
        # Load test queries
        queries = load_test_queries(args.test_file)
        print(f"Loaded {len(queries)} test queries")
        
        # Run evaluation
        results = run_evaluation(cli, queries)
        
        # Save results
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Evaluation completed. Results saved to {args.output}")
        
        # Print summary
        successful = sum(1 for r in results if r['status'] == 'success')
        print(f"Successful queries: {successful}/{len(results)}")
        
    except Exception as e:
        print(f"Evaluation error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
'''
        
        eval_runner_file = eval_dir / "runner.py"
        with open(eval_runner_file, 'w') as f:
            f.write(eval_runner)
    
    def cleanup_placeholders(self) -> None:
        """Clean up placeholder files after real data is added."""
        print("Cleaning up placeholder files...")
        
        # Remove placeholder PDFs
        data_dir = self.base_dir / "data"
        
        for item in data_dir.rglob("*.pdf"):
            try:
                # Check if it's a placeholder (simple heuristic)
                if item.stat().st_size < 1000:  # Less than 1KB
                    item.unlink()
                    print(f"  Removed placeholder: {item}")
            except Exception as e:
                print(f"  Warning: Could not remove {item}: {e}")


def main():
    """Main initialization entry point."""
    print("Clinical RAG System Initialization")
    print("=" * 40)
    
    initializer = SystemInitializer()
    initializer.initialize_system()
    
    # Ask if user wants to create evaluation setup
    try:
        response = input("\nCreate evaluation setup? (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            initializer.create_evaluation_setup()
            print("Evaluation setup created successfully!")
    except KeyboardInterrupt:
        print("\nSkipping evaluation setup.")


if __name__ == "__main__":
    main()


