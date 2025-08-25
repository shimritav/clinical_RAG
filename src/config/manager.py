"""Configuration management for the Clinical RAG system."""

import os
from pathlib import Path
from typing import Any, Dict
import yaml
from dotenv import load_dotenv

from ..models.exceptions import ConfigurationError


class ConfigManager:
    """Manages system configuration from YAML and environment variables."""
    
    def __init__(self, config_path: str = "config/default.yaml"):
        """Initialize configuration manager.
        
        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = {}
        self._load_config()
        self._validate_config()
    
    def _load_config(self) -> None:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise ConfigurationError(f"Configuration file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load environment variables
        load_dotenv()
    
    def _validate_config(self) -> None:
        """Validate required configuration values."""
        required_sections = ['openai', 'router', 'agents', 'retrieval', 'scoring', 'evaluation']
        for section in required_sections:
            if section not in self.config:
                raise ConfigurationError(f"Missing required configuration section: {section}")
        
        # Validate OpenAI API key
        api_key_env = self.config['openai']['api_key_env']
        if not os.getenv(api_key_env):
            raise ConfigurationError(f"Environment variable {api_key_env} not set")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by dot-notation key.
        
        Args:
            key: Configuration key in dot notation (e.g., 'openai.model')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_openai_config(self) -> Dict[str, Any]:
        """Get OpenAI configuration with resolved environment variables."""
        openai_config = self.config['openai'].copy()
        api_key_env = openai_config['api_key_env']
        openai_config['api_key'] = os.getenv(api_key_env)
        return openai_config
    
    def get_retrieval_config(self) -> Dict[str, Any]:
        """Get retrieval configuration."""
        return self.config['retrieval']
    
    def get_agents_config(self) -> Dict[str, Any]:
        """Get agents configuration."""
        return self.config['agents']
    
    def get_scoring_config(self) -> Dict[str, Any]:
        """Get scoring configuration."""
        return self.config['scoring']
    
    def get_evaluation_config(self) -> Dict[str, Any]:
        """Get evaluation configuration."""
        return self.config['evaluation']
    
    def get_paths(self) -> Dict[str, Path]:
        """Get configured paths as Path objects."""
        paths = self.config.get('paths', {})
        return {k: Path(v) for k, v in paths.items()}
    
    def get_chunking_config(self) -> Dict[str, Any]:
        """Get chunking configuration."""
        return self.config.get('chunking', {})
    
    def update_config(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values.
        
        Args:
            updates: Dictionary of configuration updates
        """
        for key, value in updates.items():
            keys = key.split('.')
            config_section = self.config
            
            # Navigate to the parent of the target key
            for k in keys[:-1]:
                if k not in config_section:
                    config_section[k] = {}
                config_section = config_section[k]
            
            # Set the value
            config_section[keys[-1]] = value
        
        self._validate_config()
    
    def save_config(self, output_path: str = None) -> None:
        """Save current configuration to file.
        
        Args:
            output_path: Path to save configuration (defaults to original path)
        """
        output_path = output_path or self.config_path
        
        # Remove API key from saved config
        config_to_save = self.config.copy()
        if 'openai' in config_to_save and 'api_key' in config_to_save['openai']:
            del config_to_save['openai']['api_key']
        
        with open(output_path, 'w') as f:
            yaml.dump(config_to_save, f, default_flow_style=False, indent=2)

