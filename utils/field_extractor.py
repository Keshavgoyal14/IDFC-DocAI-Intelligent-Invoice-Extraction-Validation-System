"""
Field Extraction using Layout Analysis
"""

import cv2
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class FieldExtractor:
    """Extracts fields using layout analysis"""
    
    def __init__(self, config: Dict):
        self.config = config
    
    def extract(self, ocr_results: List[Dict], image: np.ndarray) -> Dict:
        """Extract fields from OCR results"""
        fields = {
            'dealer_name': None,
            'model_name': None,
            'horse_power': None,
            'asset_cost': None
        }
        
        try:
            regions = self._group_into_regions(ocr_results, image)
            for region in regions:
                self._analyze_region(region, fields)
        except Exception as e:
            logger.error(f"Field extraction error: {e}")
        
        return fields
    
    def _group_into_regions(self, ocr_results: List[Dict], image: np.ndarray) -> List[Dict]:
        """Group OCR results into horizontal regions"""
        regions = []
        
        if not ocr_results:
            return regions
        
        sorted_results = sorted(
            ocr_results,
            key=lambda x: self._get_bbox_center(x['bbox'])[1]
        )
        
        current_group = []
        prev_y = None
        
        for result in sorted_results:
            y_center = self._get_bbox_center(result['bbox'])[1]
            
            if prev_y is None or abs(y_center - prev_y) < 50:
                current_group.append(result)
            else:
                if current_group:
                    regions.append({
                        'items': current_group,
                        'text': ' '.join([item['text'] for item in current_group])
                    })
                current_group = [result]
            
            prev_y = y_center
        
        if current_group:
            regions.append({
                'items': current_group,
                'text': ' '.join([item['text'] for item in current_group])
            })
        
        return regions
    
    def _analyze_region(self, region: Dict, fields: Dict) -> None:
        """Analyze a region for field information"""
        pass  # Placeholder for future enhancements
    
    def _get_bbox_center(self, bbox: List) -> tuple:
        """Get center of bounding box"""
        if isinstance(bbox, list) and len(bbox) > 0:
            points = np.array(bbox)
            center_x = np.mean(points[:, 0])
            center_y = np.mean(points[:, 1])
            return (center_x, center_y)
        return (0, 0)