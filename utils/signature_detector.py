"""
Signature and Stamp Detection using YOLOv8
- Uses custom trained YOLOv8 model (best.pt)
- Classes:
    0 = signature
    1 = stamp
- Falls back to heuristic detection if model fails
"""

import cv2
import numpy as np
from typing import Dict
import logging
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class SignatureDetector:
    """Detect signatures and stamps from invoice images"""

    def __init__(self, config: Dict):
        self.config = config

        # ✅ USE YOUR TRAINED MODEL
        model_path = config.get("yolo_model", "best.pt")

        try:
            self.model = YOLO(model_path)
            self.use_custom = True
            logger.info(f"✓ YOLO custom model loaded: {model_path}")

        except Exception as e:
            logger.warning(
                f"⚠️ Failed to load best.pt, falling back to yolov8n.pt: {e}"
            )
            try:
                self.model = YOLO("yolov8n.pt")
            except Exception:
                self.model = None
            self.use_custom = False

        self.sig_threshold = config.get("signature_threshold", 0.25)
        self.stamp_threshold = config.get("stamp_threshold", 0.25)

    # --------------------------------------------------

    def detect_signature(self, image: np.ndarray) -> Dict:
        return self._detect(image, target="signature")

    def detect_stamp(self, image: np.ndarray) -> Dict:
        return self._detect(image, target="stamp")

    # --------------------------------------------------

    def _detect(self, image: np.ndarray, target: str) -> Dict:
        empty = {"present": False, "bbox": None, "confidence": 0.0}

        if self.model is None:
            return empty

        conf = (
            self.sig_threshold
            if target == "signature"
            else self.stamp_threshold
        )

        try:
            results = self.model(image, conf=conf, verbose=False)

            if not results or not results[0].boxes:
                return empty

            if self.use_custom:
                return self._parse_custom(results[0], target)

            # fallback
            if target == "signature":
                dets = self._heuristic_signature(results[0], image)
            else:
                dets = self._heuristic_stamp(results[0], image)

            if not dets:
                return empty

            best = max(dets, key=lambda x: x["confidence"])
            best["present"] = True
            best["confidence"] = round(best["confidence"], 3)
            return best

        except Exception as e:
            logger.error(f"{target} detection error: {e}")
            return empty

    # --------------------------------------------------

    def _parse_custom(self, results, target: str) -> Dict:
        """
        Custom model class mapping:
        0 = signature
        1 = stamp
        """

        cls_id = 0 if target == "signature" else 1
        best = None

        for box in results.boxes:
            if int(box.cls[0]) != cls_id:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())

            candidate = {
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": conf,
            }

            if best is None or conf > best["confidence"]:
                best = candidate

        if best:
            return {
                "present": True,
                "bbox": best["bbox"],
                "confidence": round(best["confidence"], 3),
            }

        return {"present": False, "bbox": None, "confidence": 0.0}

    # --------------------------------------------------
    # FALLBACK HEURISTICS (ONLY USED IF MODEL FAILS)
    # --------------------------------------------------

    def _heuristic_signature(self, results, image):
        detections = []
        img_h, img_w = image.shape[:2]

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())

            w, h = x2 - x1, y2 - y1
            aspect = w / (h + 1e-5)
            area = w * h
            pos = (y1 + h / 2) / img_h

            if aspect > 1.6 and 400 < area < (img_h * img_w * 0.4) and pos > 0.55:
                detections.append(
                    {
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "confidence": conf,
                    }
                )

        return detections

    def _heuristic_stamp(self, results, image):
        detections = []
        img_h, img_w = image.shape[:2]
        max_area = img_h * img_w * 0.15

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())

            w, h = x2 - x1, y2 - y1
            aspect = w / (h + 1e-5)
            area = w * h

            if 0.6 < aspect < 1.4 and 900 < area < max_area:
                detections.append(
                    {
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "confidence": conf,
                    }
                )

        return detections
