"""
Configuration Module
Loads and provides access to configuration settings for the voice navigator.
"""

import os
from pathlib import Path
from typing import Any, Optional
import yaml


class Config:
    """
    Configuration manager that loads settings from config.yaml.
    Supports environment variable overrides.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path: Path to config.yaml file. Defaults to config/config.yaml
        """
        if config_path is None:
            # Default to config/config.yaml in project root
            config_path = os.environ.get(
                'CONFIG_PATH',
                str(Path(__file__).parent.parent / 'config' / 'config.yaml')
            )
        
        self._config_path = Path(config_path)
        self._config = self._load_config()
        
    def _load_config(self) -> dict[str, Any]:
        """Load configuration from YAML file."""
        if not self._config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self._config_path}")
            
        with open(self._config_path, 'r') as f:
            return yaml.safe_load(f)
            
    def _get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value by dot-separated key.
        
        Args:
            key: Dot-separated key (e.g., 'voice.sample_rate')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
                
        return value
        
    @property
    def voice(self) -> dict[str, Any]:
        """Get voice configuration section."""
        return self._config.get('voice', {})
        
    @property
    def wake_word(self) -> dict[str, Any]:
        """Get wake word configuration section."""
        return self._config.get('wake_word', {})
        
    @property
    def embedding(self) -> dict[str, Any]:
        """Get embedding configuration section."""
        return self._config.get('embedding', {})
        
    @property
    def database(self) -> dict[str, Any]:
        """Get database configuration section."""
        return self._config.get('database', {})
        
    @property
    def reports(self) -> dict[str, Any]:
        """Get reports configuration section."""
        return self._config.get('reports', {})
        
    @property
    def matching(self) -> dict[str, Any]:
        """Get matching configuration section."""
        return self._config.get('matching', {})
        
    @property
    def sample_rate(self) -> int:
        """Get audio sample rate."""
        return self._get('voice.sample_rate', 16000)
        
    @property
    def chunk_size(self) -> int:
        """Get audio chunk size."""
        return self._get('voice.chunk_size', 4000)
        
    @property
    def vosk_model_path(self) -> str:
        """Get Vosk model path."""
        return self._get('voice.vosk_model_path', './models/vosk')
        
    @property
    def wake_word_enabled(self) -> bool:
        """Check if wake word detection is enabled."""
        return self._get('wake_word.enabled', True)
        
    @property
    def wake_word_model_path(self) -> str:
        """Get wake word model path."""
        return self._get('wake_word.model_path', './models/porcupine')
        
    @property
    def wake_word_sensitivity(self) -> float:
        """Get wake word detection sensitivity."""
        return self._get('wake_word.sensitivity', 0.7)
        
    @property
    def embedding_model_name(self) -> str:
        """Get embedding model name."""
        return self._get('embedding.model_name', 'all-MiniLM-L6-v2')
        
    @property
    def embedding_device(self) -> str:
        """Get embedding model device."""
        return self._get('embedding.device', 'cpu')
        
    @property
    def chroma_path(self) -> str:
        """Get ChromaDB storage path."""
        return self._get('database.chroma_path', './data/chroma_db')
        
    @property
    def chroma_collection_name(self) -> str:
        """Get ChromaDB collection name."""
        return self._get('database.collection_name', 'reports')
        
    @property
    def reports_data_file(self) -> str:
        """Get reports JSON file path."""
        return self._get('reports.data_file', './data/reports.json')
        
    @property
    def min_confidence(self) -> float:
        """Get minimum matching confidence threshold."""
        return self._get('matching.min_confidence', 0.7)
        
    def reload(self) -> None:
        """Reload configuration from file."""
        self._config = self._load_config()
