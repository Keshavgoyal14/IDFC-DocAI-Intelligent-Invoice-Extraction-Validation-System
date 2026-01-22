"""
Configuration management
"""

import yaml
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/default_config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    config_file = Path(config_path)
    
    if not config_file.exists():
        logger.warning(f"Config file {config_path} not found, using defaults")
        return get_default_config()
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config or get_default_config()
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return get_default_config()


def get_default_config() -> Dict[str, Any]:
    """Get default configuration"""
    return {
        'use_gpu': False,
        'ocr_engine': 'paddleocr',
        'languages': ['en', 'hi'],
        'confidence_threshold': 0.5,
        'cost_per_second': 0.000001,
        'max_processing_time': 30,
        'batch_size': 4,
        'output_format': 'json',
        'llm': {
            'enabled': True,
            'model_name': 'gemini-2.0-flash',
            'temperature': 0.2,
            'max_tokens': 1024
        }
    }