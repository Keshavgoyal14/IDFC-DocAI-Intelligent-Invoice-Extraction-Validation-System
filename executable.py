#!/usr/bin/env python3
"""
Document AI Invoice Field Extraction Pipeline
EasyOCR + Gemini (Primary Brain) + YOLO (Sign/Stamp Only)
Supports: Images (JPG, PNG, etc.) and PDFs
"""

import json, os, time, sys, logging, tempfile
from pathlib import Path
from dotenv import load_dotenv

import cv2
import numpy as np
import easyocr
import fitz  # PyMuPDF

from utils.signature_detector import SignatureDetector
from utils.llm_extractor import LLMExtractor
from utils.validators import normalize_fields, validate_output
from utils.config import load_config

# Suppress all logging
logging.basicConfig(level=logging.CRITICAL)
logging.getLogger().setLevel(logging.CRITICAL)
for name in ['__main__', 'extraction.signature_detector', 'extraction.llm_extractor', 'google_genai.models', 'httpx']:
    logging.getLogger(name).setLevel(logging.CRITICAL)

import warnings
warnings.filterwarnings('ignore')


class DocumentAIPipeline:

    def __init__(self, config_path="config/default_config.yaml"):

        load_dotenv()
        self.config = load_config(config_path)

        self.ocr = easyocr.Reader(['en'], gpu=False, verbose=False)
        self.signature_detector = SignatureDetector(self.config)

        self.llm = None
        if os.getenv("GEMINI_API_KEY"):
            self.llm = LLMExtractor(self.config)


    # ----------------------------------------------------

    def _load_document(self, file_path: str) -> list:
        """Convert document (PDF or image) to list of numpy arrays"""
        
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            try:
                pdf = fitz.open(file_path)
                img_arrays = []
                
                for page_num in range(len(pdf)):
                    page = pdf[page_num]
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
                    img_arrays.append(img_bgr)
                
                pdf.close()
                return img_arrays
            
            except Exception as e:
                raise ValueError(f"Failed to convert PDF: {e}")
        
        else:
            img = cv2.imread(file_path)
            if img is None:
                raise ValueError(f"Could not read image: {file_path}")
            return [img]


    # ----------------------------------------------------

    def process_document(self, file_path: str) -> dict:

        start = time.time()
        doc_id = Path(file_path).stem

        try:
            images = self._load_document(file_path)
        except Exception as e:
            return self._error(doc_id, f"load error: {str(e)}")

        img = images[0]

        # -------- OCR --------
        ocr = self._run_ocr(img)
        ocr_text = " ".join([x["text"] for x in ocr])

        # -------- LLM FIRST --------
        fields = {
            "dealer_name": None,
            "model_name": None,
            "horse_power": None,
            "asset_cost": None
        }

        if self.llm:
            temp_dir = tempfile.gettempdir()
            temp_path = os.path.join(temp_dir, f"temp_page_{doc_id}.jpg")
            cv2.imwrite(temp_path, img)
            
            try:
                llm_fields = self.llm.extract_fields(
                    image_path=temp_path,
                    ocr_text=ocr_text,
                    ocr_results=ocr
                )
                fields.update(llm_fields)
            except Exception:
                pass
            finally:
                try:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                except:
                    pass

        # -------- YOLO ONLY FOR SIGN/STAMP --------
        fields["signature"] = self.signature_detector.detect_signature(img)
        fields["stamp"] = self.signature_detector.detect_stamp(img)

        fields = normalize_fields(fields)

        conf = self._confidence(fields)

        out = {
            "doc_id": doc_id,
            "fields": {
                "dealer_name": fields.get("dealer_name"),
                "model_name": fields.get("model_name"),
                "horse_power": fields.get("horse_power"),
                "asset_cost": fields.get("asset_cost"),
                "signature": fields.get("signature"),
                "stamp": fields.get("stamp"),
            },
            "confidence": round(conf, 3),
            "processing_time_sec": round(time.time()-start, 2),
            "cost_estimate_usd": 0.00001
        }

        validate_output(out)
        return out


    # ----------------------------------------------------

    def _run_ocr(self, img):

        res = self.ocr.readtext(img, detail=1)
        return [
            {"bbox": r[0], "text": r[1], "confidence": r[2]}
            for r in res
        ]


    # ----------------------------------------------------

    def _confidence(self, f):

        s = []

        for k in ["dealer_name","model_name","horse_power","asset_cost"]:
            s.append(0.8 if f.get(k) else 0.3)

        s.append(0.9 if f.get("signature",{}).get("present") else 0.5)
        s.append(0.9 if f.get("stamp",{}).get("present") else 0.5)

        return float(np.mean(s))


    # ----------------------------------------------------

    def _error(self, doc_id, msg):

        return {
            "doc_id": doc_id,
            "fields": {
                "dealer_name": None,
                "model_name": None,
                "horse_power": None,
                "asset_cost": None,
                "signature": {"present": False, "bbox": None},
                "stamp": {"present": False, "bbox": None},
            },
            "confidence": 0.0,
            "processing_time_sec": 0,
            "cost_estimate_usd": 0
        }



def main():

    pipe = DocumentAIPipeline()

    path = Path(sys.argv[1])
    r = pipe.process_document(str(path))

    print(json.dumps(r, indent=2, ensure_ascii=False))
    
    # Save to sample_output folder (prevent duplicates)
    output_dir = Path("sample_output")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / f"{r['doc_id']}.json"
    
    # Check if file already exists
    if output_file.exists():
        # Remove old file to prevent duplicates
        output_file.unlink()
    
    # Save new result
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(r, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()