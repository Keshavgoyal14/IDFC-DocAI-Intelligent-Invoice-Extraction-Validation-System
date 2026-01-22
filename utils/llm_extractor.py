import json
import logging
from typing import Dict, List
import os
import re
import cv2
from google import genai
from google.genai.types import Part

logger = logging.getLogger(__name__)


class LLMExtractor:

    def __init__(self, config: Dict):
        self.config = config
        self.model_name = config.get("llm", {}).get(
            "model_name", "gemini-2.0-flash"
        )

        try:
            self.client = genai.Client(
                api_key=os.getenv("GEMINI_API_KEY")
            )
            logger.info("✓ Gemini client initialized")
        except Exception as e:
            logger.error(f"Gemini initialization failed: {e}")
            self.client = None


    # =====================================================
    # 🔴 THIS METHOD WAS MISSING → NOW ADDED
    # =====================================================

    def _create_prompt(self, ocr_text: str) -> str:

        return f"""
YOU ARE A VISION MODEL EXTRACTING FIELDS FROM A TRACTOR LOAN DOCUMENT.

MULTIPLE MODELS EXIST → YOU MUST CHOOSE ONE BEST MODEL.

SELECTION LOGIC:

1) PRIORITY SIGNALS
- Row with Qty = 1
- Row with price near it
- Handwritten mark near model

2) PRICE MATCH
- Model whose price matches asset_cost

3) POSITION
- Near total amount block
- Near signature area

4) IF AMBIGUOUS
- Choose popular tractor in 30–60 HP range

RULES:
- REJECT PIN / GST / BANK TEXT
- Dealer must be TRACTOR DEALER, not bank
- MODEL MUST CONTAIN TRACTOR BRAND

RETURN ONLY JSON:

{{
  "dealer_name": "tractor dealer name",
  "model_name": "SELECTED BRAND MODEL",
  "horse_power": number or null,
  "asset_cost": number or null,
  "reason": "why this model chosen"
}}

OCR TEXT:
{ocr_text[:2500]}
"""


    # =====================================================

    def extract_fields(
        self, image_path: str, ocr_text: str, ocr_results: List[Dict]
    ) -> Dict:

        if not self.client:
            return {}

        try:
            img = cv2.imread(image_path)
            h, w = img.shape[:2]

            if h > 1500:
                scale = 1500 / h
                img = cv2.resize(img, (int(w * scale), 1500))

            _, buf = cv2.imencode(".png", img)
            img_bytes = buf.tobytes()

            prompt = self._create_prompt(ocr_text)

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[
                    prompt,
                    Part.from_bytes(data=img_bytes, mime_type="image/png"),
                ],
            )

            return self._parse_response(response.text)

        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return {}


    # =====================================================

    def _parse_response(self, text: str) -> Dict:

        try:
            t = text.strip()

            if "```" in t:
                t = t.split("```")[1].replace("json", "")

            data = json.loads(t)

            out = {}

            for k in ["dealer_name", "model_name", "horse_power", "asset_cost"]:
                v = data.get(k)

                if k in ["horse_power", "asset_cost"] and v:
                    try:
                        v = int(float(v))
                    except:
                        v = None

                # ---- MODEL CLEANING ----
                if k == "model_name" and v:
                    low = v.lower()

                    if any(x in low for x in ["pin", "gst", "bank"]):
                        v = None

                out[k] = v
                out[f"{k}_confidence"] = 0.8 if v else 0.0

            return out

        except Exception as e:
            logger.error(f"Parse error: {e}")
            return {}
