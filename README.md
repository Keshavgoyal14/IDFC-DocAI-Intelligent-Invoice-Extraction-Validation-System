# 🧠 IDFC DocAI — Intelligent Invoice Extraction & Validation System

A powerful document AI pipeline for automated extraction, validation, and processing of invoice data from images and PDFs. Combines EasyOCR, Google Gemini LLM, and YOLOv8 object detection for accurate field extraction and signature/stamp detection.

## Features

- **Multi-Format Support**: Process JPG, PNG, and PDF documents
- **Advanced OCR**: EasyOCR with configurable language support
- **LLM-Powered Extraction**: Google Gemini 2.0 Flash for intelligent field extraction
- **Signature & Stamp Detection**: YOLOv8-based detection with bounding boxes
- **Field Validation**: Built-in validators for data quality assurance
- **Cost Tracking**: Real-time cost estimation for API usage
- **Batch Processing**: Handle multiple documents efficiently
- **Confidence Scoring**: Get reliability metrics for extracted fields

## Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional, but recommended for OCR)
- Google Gemini API key

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd IDFC-DocAI
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

Linux / Mac:
```bash
source venv/bin/activate
```

Windows:
```bash
venv\Scripts\activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Setup

Create `.env` file:

```bash
touch .env
```

Add Gemini API key:

```bash
echo GEMINI_API_KEY=YOUR_API_KEY >> .env
```

---

## 📂 Project Structure

```bash
IDFC-DocAI/
├── executable.py                 # Main pipeline
├── extraction/
│   ├── llm_extractor.py          # Gemini LLM logic
│   ├── signature_detector.py     # YOLOv8 detection
├── utils/
│   ├── config.py                 # Config loader
│   ├── validators.py             # Field validation
├── config/
│   └── default_config.yaml      # Configuration settings
├── utils/
│   ├── config.py                # Config loader
│   ├── field_extractor.py       # Field extraction logic
│   ├── llm_extractor.py         # Gemini API integration
│   ├── signature_detector.py    # YOLOv8 signature/stamp detection
│   └── validators.py            # Output validation
├── sample_output/               # Example JSON outputs
├── train/                       # Training scripts (if applicable)
├── best.pt                      # YOLOv8 signature detector model
├── yolov8n.pt                   # Base YOLOv8 model
├── requirements.txt             # Python dependencies
└── .gitignore                   # Git ignore rules
