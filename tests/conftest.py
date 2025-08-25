# Test configuration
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
