"""Sample unit tests for Clinical RAG system."""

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
