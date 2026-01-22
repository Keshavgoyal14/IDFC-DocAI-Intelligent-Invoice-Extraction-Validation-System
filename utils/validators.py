"""
Output Validation and Field Normalization
"""

from typing import Dict, Any
import re
import logging

logger = logging.getLogger(__name__)


def validate_output(output: Dict[str, Any]) -> bool:
    """Validate output JSON structure"""
    required = ['doc_id', 'fields', 'confidence', 'processing_time_sec', 'cost_estimate_usd']
    
    if not all(k in output for k in required):
        logger.error(f"Missing keys: {set(required) - set(output.keys())}")
        return False
    
    fields = output.get('fields', {})
    required_fields = ['dealer_name', 'model_name', 'horse_power', 'asset_cost', 'signature', 'stamp']
    
    if not all(k in fields for k in required_fields):
        logger.error(f"Missing fields: {set(required_fields) - set(fields.keys())}")
        return False
    
    return True


def normalize_fields(fields: Dict) -> Dict:
    """Normalize field types"""
    normalized = fields.copy()
    
    if normalized.get('horse_power') is not None:
        try:
            normalized['horse_power'] = int(float(str(normalized['horse_power'])))
        except (ValueError, TypeError):
            normalized['horse_power'] = None
    
    if normalized.get('asset_cost') is not None:
        try:
            cost_str = str(normalized['asset_cost']).replace(',', '')
            normalized['asset_cost'] = int(float(cost_str))
        except (ValueError, TypeError):
            normalized['asset_cost'] = None
    
    if normalized.get('dealer_name'):
        normalized['dealer_name'] = str(normalized['dealer_name']).strip().title()
    
    if normalized.get('model_name'):
        normalized['model_name'] = str(normalized['model_name']).strip().upper()
    
    return normalized