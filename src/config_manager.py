"""
Configuration Management for Relation Extraction Project

This module handles configuration loading, validation, and management
for the relation extraction system.
"""

import json
import yaml
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for ML models."""
    spacy_model: str = "en_core_web_sm"
    transformer_model: str = "facebook/bart-large-mnli"
    device: str = "auto"
    batch_size: int = 16
    max_length: int = 512
    confidence_threshold: float = 0.5


@dataclass
class DataConfig:
    """Configuration for data processing."""
    training_samples: int = 1000
    test_samples: int = 200
    validation_split: float = 0.2
    data_dir: str = "data"
    output_dir: str = "outputs"


@dataclass
class UIConfig:
    """Configuration for user interface."""
    port: int = 8501
    host: str = "localhost"
    debug: bool = False
    theme: str = "light"


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: Optional[str] = None


@dataclass
class AppConfig:
    """Main application configuration."""
    model: ModelConfig
    data: DataConfig
    ui: UIConfig
    logging: LoggingConfig
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'AppConfig':
        """Create AppConfig from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            data=DataConfig(**config_dict.get('data', {})),
            ui=UIConfig(**config_dict.get('ui', {})),
            logging=LoggingConfig(**config_dict.get('logging', {}))
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'model': asdict(self.model),
            'data': asdict(self.data),
            'ui': asdict(self.ui),
            'logging': asdict(self.logging)
        }


class ConfigManager:
    """
    Manages application configuration loading and validation.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path or "config/config.yaml"
        self.config: Optional[AppConfig] = None
    
    def load_config(self, config_path: Optional[str] = None) -> AppConfig:
        """
        Load configuration from file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            AppConfig object
        """
        if config_path:
            self.config_path = config_path
        
        if not os.path.exists(self.config_path):
            logger.warning(f"Config file {self.config_path} not found, using defaults")
            self.config = self._create_default_config()
            return self.config
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                if self.config_path.endswith('.yaml') or self.config_path.endswith('.yml'):
                    config_dict = yaml.safe_load(f)
                elif self.config_path.endswith('.json'):
                    config_dict = json.load(f)
                else:
                    raise ValueError(f"Unsupported config file format: {self.config_path}")
            
            self.config = AppConfig.from_dict(config_dict)
            logger.info(f"Loaded configuration from {self.config_path}")
            
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            logger.info("Using default configuration")
            self.config = self._create_default_config()
        
        return self.config
    
    def save_config(self, config: AppConfig, output_path: Optional[str] = None) -> str:
        """
        Save configuration to file.
        
        Args:
            config: Configuration to save
            output_path: Output file path
            
        Returns:
            Path to saved file
        """
        if not output_path:
            output_path = self.config_path
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        try:
            config_dict = config.to_dict()
            
            with open(output_path, 'w', encoding='utf-8') as f:
                if output_path.endswith('.yaml') or output_path.endswith('.yml'):
                    yaml.dump(config_dict, f, default_flow_style=False, indent=2)
                elif output_path.endswith('.json'):
                    json.dump(config_dict, f, indent=2, ensure_ascii=False)
                else:
                    raise ValueError(f"Unsupported output format: {output_path}")
            
            logger.info(f"Saved configuration to {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error saving config: {e}")
            raise
    
    def _create_default_config(self) -> AppConfig:
        """Create default configuration."""
        return AppConfig(
            model=ModelConfig(),
            data=DataConfig(),
            ui=UIConfig(),
            logging=LoggingConfig()
        )
    
    def validate_config(self, config: AppConfig) -> bool:
        """
        Validate configuration values.
        
        Args:
            config: Configuration to validate
            
        Returns:
            True if valid, False otherwise
        """
        try:
            # Validate model config
            if config.model.confidence_threshold < 0 or config.model.confidence_threshold > 1:
                logger.error("Confidence threshold must be between 0 and 1")
                return False
            
            if config.model.batch_size <= 0:
                logger.error("Batch size must be positive")
                return False
            
            if config.model.max_length <= 0:
                logger.error("Max length must be positive")
                return False
            
            # Validate data config
            if config.data.validation_split < 0 or config.data.validation_split > 1:
                logger.error("Validation split must be between 0 and 1")
                return False
            
            if config.data.training_samples <= 0:
                logger.error("Training samples must be positive")
                return False
            
            # Validate UI config
            if config.ui.port <= 0 or config.ui.port > 65535:
                logger.error("Port must be between 1 and 65535")
                return False
            
            logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            return False
    
    def get_config(self) -> AppConfig:
        """
        Get current configuration.
        
        Returns:
            Current AppConfig object
        """
        if self.config is None:
            self.config = self.load_config()
        return self.config
    
    def update_config(self, updates: Dict[str, Any]) -> AppConfig:
        """
        Update configuration with new values.
        
        Args:
            updates: Dictionary with updates
            
        Returns:
            Updated AppConfig object
        """
        if self.config is None:
            self.config = self.load_config()
        
        config_dict = self.config.to_dict()
        
        # Update nested dictionaries
        for key, value in updates.items():
            if isinstance(value, dict) and key in config_dict:
                config_dict[key].update(value)
            else:
                config_dict[key] = value
        
        self.config = AppConfig.from_dict(config_dict)
        return self.config
