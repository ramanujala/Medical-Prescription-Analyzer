# AI Prescription Analyzer

A full-stack web application that extracts and analyzes information from handwritten and printed medical prescriptions using a Hybrid OCR + NLP pipeline.

---

## Features

| Layer | What it does |
|---|---|
| **Image Preprocessing** | Deskew, denoise & adaptive-threshold every image before OCR for maximum accuracy |
| **Hybrid OCR** | EasyOCR detects text layout; low-confidence words are re-processed by a custom fine-tuned TrOCR model |
| **Text Normalization** | Post-OCR cleaning fixes common character confusions (`m9→mg`, `ta6→tab`, spacing) |
| **Confidence Highlighting** | Frontend shows blue (medicine), yellow (medium confidence), red (low confidence) highlights with hover tooltips |
| **NLP Extraction** | spaCy + Regex extracts medicines, dosages, frequencies, and instruction phrases |
| **Indian Prescription Support** | Recognizes Indian schedule notation (`1-0-1`), Latin abbreviations (`OD`, `BD`, `TDS`, `QID`, `SOS`) |
| **Drug Registry** | 30-entry Indian drug database (Dolo, Augmentin, Allegra, Cifran, Combiflam, Ecosprin, etc.) with automatic fallback to OpenFDA |
| **Safety Screening** | Flags restricted/unsafe drugs, shows side effects, boxed warnings, and alternative therapeutics |
| **MongoDB Integration** | Asynchronously stores all parsed results |

---

## Tech Stack

| Area | Technology |
|---|---|
| Frontend | React 18, Vite, Framer Motion, Vanilla CSS |
| Backend | FastAPI, Uvicorn |
| OCR | EasyOCR (layout detection) + TrOCR `microsoft/trocr-base-handwritten` (fine-tuned) |
| NLP | spaCy `en_core_web_md` (or `sm` fallback) |
| Image Processing | OpenCV, Pillow, NumPy |
| Drug Data | Local Indian Registry + OpenFDA REST API |
| Database | MongoDB (via Motor async driver) |

---

## Prerequisites

- **Python 3.9+**
- **Node.js 18+** & **npm**
- **MongoDB** running on `localhost:27017`
- *(Optional)* NVIDIA GPU with CUDA for faster TrOCR inference

---

## Setup & Run

### 1. Backend

```bash
cd "backend"

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt

# Download spaCy medium model (recommended for better NER accuracy)
python -m spacy download en_core_web_md

# Start the API server
uvicorn main:app --reload --port 8000
```

> **First run note:** EasyOCR and TrOCR model weights will be downloaded automatically (may take a few minutes).

### 2. Frontend

```bash
cd "frontend"
npm install
npm run dev
```

Open the `localhost` URL shown in the terminal.

---

## Training the Custom TrOCR Model

The backend ships with a fine-tuned TrOCR checkpoint in `backend/custom_medical_ocr_model/`. To retrain on new data:

```bash
# 1. Generate pseudo-labels from raw images
cd backend
python pseudo_labeler.py
# → Produces data/labels.csv  (MUST manually review before training!)

# 2. Fine-tune the model
python train_custom_ocr.py
```

The training script automatically:
- Handles both `file_name`/`Images` and `text`/`Text` CSV column variants
- Skips `UNREADABLE` / `ERROR` pseudo-labels from the pseudo-labeler
- Evaluates on **Character Error Rate (CER)** every 500 steps
- Applies **Early Stopping** (patience = 3) to prevent overfitting
- Uses **beam search** (n=4) for higher-quality decoding

---

## Project Structure

```
medical prescription/
├── backend/
│   ├── main.py                   # FastAPI app & API endpoints
│   ├── pipeline.py               # End-to-end orchestration
│   ├── ocr_extractor.py          # Hybrid OCR (EasyOCR + TrOCR + preprocessing)
│   ├── nlp_pipeline.py           # spaCy NER + Regex extraction
│   ├── medical_api.py            # Indian drug registry + OpenFDA fallback
│   ├── recommendations.py        # Alternative drug suggestions
│   ├── services.py               # Thin delegation layer
│   ├── train_custom_ocr.py       # TrOCR fine-tuning script
│   ├── pseudo_labeler.py         # Auto-label raw images for training
│   ├── requirements.txt
│   └── custom_medical_ocr_model/ # Fine-tuned checkpoint (checkpoint-1500)
├── frontend/
│   └── src/
│       ├── App.jsx               # Main UI with confidence-aware highlighting
│       └── index.css             # Premium design system
├── data/                         # Raw prescription images + labels.csv
├── RxHandBD-ML/                  # Training dataset
└── README.md
```

---

## OCR Confidence Legend

| Colour | Meaning |
|---|---|
| 🔵 Blue highlight | Detected medicine name |
| 🟡 Yellow underline | Medium OCR confidence (55–75%) — likely correct, verify if critical |
| 🔴 Red wavy underline | Low OCR confidence (<55%) — review manually |
