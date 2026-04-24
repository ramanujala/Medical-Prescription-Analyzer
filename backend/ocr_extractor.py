import io
import re
import os
import logging
import cv2
import numpy as np
import easyocr
import torch
import base64
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from difflib import get_close_matches

# Import drug registry if available
try:
    from medical_api import INDIAN_DRUG_REGISTRY
except ImportError:
    INDIAN_DRUG_REGISTRY = {}

logger = logging.getLogger(__name__)

# ── Model paths ────────────────────────────────────────────────────────────────
PROCESSOR_NAME = "microsoft/trocr-base-handwritten"
MODEL_DIR = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\backend\custom_medical_ocr_model\checkpoint-1500"

CROP_PADDING = 5
COMMON_MEDS_VOCAB = set(INDIAN_DRUG_REGISTRY.keys())

logger.info("Initializing Visual-Extraction OCR Architecture...")

try:
    processor = TrOCRProcessor.from_pretrained(PROCESSOR_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.to(device).half()
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
except Exception as e:
    logger.error(f"Failed to load OCR modules: {e}")
    processor, model, reader = None, None, None


# ── Extraction Helpers ────────────────────────────────────────────────────────

def get_base64_crop(img_np: np.ndarray, bbox) -> str:
    """Extracts a word crop and encodes it as Base64 for frontend display."""
    try:
        (tl, tr, br, bl) = bbox
        x1 = max(int(tl[0]) - CROP_PADDING, 0); y1 = max(int(tl[1]) - CROP_PADDING, 0)
        x2 = min(int(br[0]) + CROP_PADDING, img_np.shape[1]); y2 = min(int(br[1]) + CROP_PADDING, img_np.shape[0])
        crop = img_np[y1:y2, x1:x2]
        if crop.size == 0: return None
        
        _, buffer = cv2.imencode('.jpg', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        return base64.b64encode(buffer).decode('utf-8')
    except Exception:
        return None

def resize_for_speed(img_np: np.ndarray, max_w: int = 1200) -> np.ndarray:
    h, w = img_np.shape[:2]
    if w <= max_w: return img_np
    scale = max_w / w
    new_h = int(h * scale)
    return cv2.resize(img_np, (max_w, new_h), interpolation=cv2.INTER_AREA)

def preprocess_for_detection(img_np: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.bilateralFilter(enhanced, 7, 50, 50)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2RGB)

def get_specialized_crops(img_np: np.ndarray, bbox) -> list:
    (tl, tr, br, bl) = bbox
    x1 = max(int(tl[0]) - CROP_PADDING, 0); y1 = max(int(tl[1]) - CROP_PADDING, 0)
    x2 = min(int(br[0]) + CROP_PADDING, img_np.shape[1]); y2 = min(int(br[1]) + CROP_PADDING, img_np.shape[0])
    crop = img_np[y1:y2, x1:x2]
    if crop.size == 0: return []
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return [Image.fromarray(cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)), 
            Image.fromarray(cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB))]

def ocr_voting_logic(candidates: list) -> str:
    candidates = [c.strip() for c in candidates if c.strip()]
    if not candidates: return ""
    for c in candidates:
        if c.lower() in COMMON_MEDS_VOCAB: return c
    for c in candidates:
        fuzzy = get_close_matches(c.lower(), COMMON_MEDS_VOCAB, n=1, cutoff=0.8)
        if fuzzy: return INDIAN_DRUG_REGISTRY.get(fuzzy[0], c)
    counts = {}
    for c in candidates: counts[c] = counts.get(c, 0) + 1
    winner = max(counts, key=counts.get)
    return winner if counts[winner] > 1 else max(candidates, key=len)


# ── Main extraction function ───────────────────────────────────────────────────

def extract_prescription_text(image_bytes: bytes) -> dict:
    if model is None or reader is None:
        return {"error": "OCR Engines are offline.", "raw_text": "", "cleaned_text": ""}

    try:
        image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np = np.array(image_pil)
        
        img_np = resize_for_speed(img_np)
        processed_main = preprocess_for_detection(img_np)
        detection_results = reader.readtext(processed_main)
        
        final_text = [None] * len(detection_results)
        word_confidences = []
        ensemble_queue = [] 

        for i, (bbox, easy_text, conf) in enumerate(detection_results):
            # Extract the actual image of the word for validation
            crop_b64 = get_base64_crop(img_np, bbox)

            word_confidences.append({
                "word": easy_text, 
                "confidence": round(conf, 3), 
                "source": "easyocr",
                "visual_crop": crop_b64 # <-- NEW: Visual proof for UI
            })

            if conf >= 0.85:
                final_text[i] = easy_text
                continue

            is_important = any(m in easy_text.lower() for m in ["tab", "cap", "mg", "ml", "syp", "tid", "od"])
            if conf < 0.50 or (is_important and conf < 0.80):
                views = get_specialized_crops(img_np, bbox)
                for v in views: ensemble_queue.append((i, v))
            final_text[i] = easy_text

        # Turbo Inference
        if ensemble_queue and processor is not None:
            try:
                indices = [item[0] for item in ensemble_queue]
                images  = [item[1] for item in ensemble_queue]
                
                device = "cuda" if torch.cuda.is_available() else "cpu"
                pixel_values = processor(images, return_tensors="pt").pixel_values
                if device == "cuda":
                    pixel_values = pixel_values.to(device).half()

                gen_ids = model.generate(pixel_values, max_length=32, num_beams=1) 
                results = processor.batch_decode(gen_ids, skip_special_tokens=True)

                grouped = {}
                for idx, text in zip(indices, results):
                    if idx not in grouped: grouped[idx] = []
                    grouped[idx].append(text)

                for idx, candidates in grouped.items():
                    best = ocr_voting_logic(candidates)
                    if best:
                        final_text[idx] = best
                        word_confidences[idx]["source"] = "turbo-ocr"
                        word_confidences[idx]["word"] = best
            except Exception as e:
                logger.error(f"Inference error: {e}")

        combined_text = " ".join(t for t in final_text if t)
        combined_text = re.sub(r'(\d)\s?(mg|ml|mcg|tab|cap)', r'\1\2', combined_text, flags=re.IGNORECASE)

        return {
            "raw_text": combined_text,
            "cleaned_text": combined_text,
            "word_confidences": word_confidences
        }

    except Exception as e:
        logger.error(f"Visual Extraction Fault: {e}")
        return {"error": str(e), "raw_text": "", "cleaned_text": ""}
