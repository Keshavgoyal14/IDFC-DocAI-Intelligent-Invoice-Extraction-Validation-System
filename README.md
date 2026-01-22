# IDFC DocAI: Intelligent Invoice Extraction & Validation System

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
git clone <repository-url>
cd "IDFC DocAI Intelligent Invoice Extraction & Validation System"
```

2.Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```
3.Install dependencies:
```bash
pip install -r requirements.txt
```
4.Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```
### Project Structure

├── executable.py                 # Main pipeline orchestrator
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
