# 🧠 IDFC DocAI — Intelligent Invoice Extraction & Validation System

End-to-end Document AI pipeline for extracting structured data from tractor invoices (PDF & Images) using OCR, LLM, and YOLOv8.

---

## 🚀 Use Case

Automated extraction and validation of tractor invoice data for IDFC hackathon:

- Dealer Name (fuzzy match)
- Model Name (exact match)
- Horse Power (exact match)
- Asset Cost (exact match)
- Dealer Signature (YOLO + IoU)
- Dealer Stamp (YOLO + IoU)

---

## 📊 Dataset

We use a publicly available invoice dataset for training and evaluation:

🔗 **Kaggle Dataset:**  
https://www.kaggle.com/datasets/keshavgoyal1404/invoice-dataset

### Download Dataset

```bash
kaggle datasets download -d keshavgoyal1404/invoice-dataset
unzip invoice-dataset.zip -d dataset/
```

---

## 🏗️ Architecture Pipeline

```
PDF / Image
   ↓
PDF → Image Conversion
   ↓
OCR (EasyOCR)
   ↓
LLM Reasoning (Gemini)
   ↓
YOLOv8 Detection (Signature + Stamp)
   ↓
Validation + Confidence Scoring
   ↓
Structured JSON Output
```

---

## ✨ Features

- Supports PDF, JPG, PNG invoices
- Printed + handwritten text extraction
- Gemini LLM-based intelligent field extraction
- YOLOv8 signature & stamp detection with bounding boxes
- Confidence scoring per field
- Cost & latency estimation
- Modular and reproducible architecture
- Hackathon-ready evaluation metrics

---

## 🖥️ Requirements

```
Python >= 3.8
pip
git
```

Optional:
```
CUDA GPU (recommended)
```

---

## 📥 Installation

### 1️⃣ Clone Repository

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
│   └── default_config.yaml
├── models/
│   └── best.pt                   # YOLOv8 trained model
├── train/                        # Sample invoices
├── dataset/                      # Kaggle invoice dataset
├── sample_output/
├── requirements.txt
└── README.md
```

---

## ▶️ Run the Pipeline

### 📸 Process Image

```bash
python executable.py train/sample_invoice.png
```

### 📄 Process PDF

```bash
python executable.py train/sample_invoice.pdf
```

---

## 🧠 YOLOv8 Training (Signature & Stamp)

### Dataset Structure

```bash
dataset/
├── images/
│   ├── train/
│   ├── val/
├── labels/
│   ├── train/
│   ├── val/
└── data.yaml
```

### Train YOLOv8 Model

```bash
yolo task=detect mode=train model=yolov8n.pt data=dataset/data.yaml epochs=50 imgsz=640
```

### Copy Best Model

```bash
cp runs/detect/train/weights/best.pt models/best.pt
```

---

## 📤 Sample Output

```json
{
  "dealer_name": "Jai Kudargarhi Tractors",
  "model_name": "YUVO TECH PLUS 405 DI",
  "horse_power": 39,
  "asset_cost": 770000,
  "signature": {
    "present": true,
    "bbox": [319, 868, 455, 948]
  },
  "stamp": {
    "present": true,
    "bbox": [290, 821, 454, 985]
  }
}
```

---

## 📊 Evaluation Metrics

```
Dealer Name     → fuzzy match
Model Name      → exact match
Horse Power     → exact match
Asset Cost      → exact match
Signature/Stamp → IoU > 0.5
```

---

## ⏱️ Performance

```
Latency: 8–15 seconds per document
Cost: $0.000005 – $0.00002 per document
```

---

## 🏦 Hackathon Context

```
IDFC Hackathon — Tractor Invoice Extraction & Validation
```

---

## 👨‍💻 Author

Built for IDFC Hackathon — Intelligent Document AI System 🚀
