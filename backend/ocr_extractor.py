import io
import re
import os
import logging
import cv2
import numpy as np
import easyocr
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

logger = logging.getLogger(__name__)

# ── Model paths ────────────────────────────────────────────────────────────────
PROCESSOR_NAME = "microsoft/trocr-base-handwritten"
MODEL_DIR = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\backend\custom_medical_ocr_model\checkpoint-1500"

# Confidence below which EasyOCR hands off a crop to TrOCR.
# 0.55 works well for handwritten prescriptions (was 0.75, which was too strict).
HANDWRITING_CONF_THRESHOLD = float(os.environ.get("OCR_CONF_THRESHOLD", "0.55"))

# Padding (pixels) added around each EasyOCR crop before passing to TrOCR.
CROP_PADDING = 8

logger.info("Initializing Hybrid OCR Architecture...")

try:
    processor = TrOCRProcessor.from_pretrained(PROCESSOR_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)
    reader = easyocr.Reader(['en'], gpu=True)
    logger.info("Hybrid OCR Architecture Successfully Mounted!")
except Exception as e:
    logger.error(f"Failed to load OCR modules: {e}")
    processor = None
    model = None
    reader = None


# ── Image preprocessing ────────────────────────────────────────────────────────

def preprocess_image(img_np: np.ndarray) -> np.ndarray:
    """
    Deskew, denoise, and binarize a prescription image so that OCR engines
    receive the cleanest possible input.

    Steps:
      1. Grayscale conversion – removes colour noise.
      2. Fast non-local means denoising – reduces camera grain.
      3. Adaptive Gaussian thresholding – handles uneven lighting far better
         than a global threshold.
      4. Deskew – rotates the image to compensate for tilt in handheld photos.
    """
    # 1. Grayscale
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # 2. Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # 3. Adaptive threshold (binary)
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # 4. Deskew
    try:
        coords = np.column_stack(np.where(binary > 0))
        if len(coords) > 0:
            angle = cv2.minAreaRect(coords)[-1]
            # minAreaRect returns angles in [-90, 0); normalise to a small rotation
            angle = -(90 + angle) if angle < -45 else -angle
            if abs(angle) > 0.5:   # only rotate if skew is meaningful
                h, w = binary.shape
                M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                binary = cv2.warpAffine(
                    binary, M, (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )
    except Exception as ex:
        logger.warning(f"Deskew failed (non-critical): {ex}")

    # Return as 3-channel RGB so both EasyOCR and TrOCR receive the expected format
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)


# ── Text post-processing ───────────────────────────────────────────────────────

# Common OCR character confusions in medical/handwritten text
_OCR_FIXES = [
    (r'\bm9\b',                           'mg'),       # '9' misread as 'g'
    (r'\bta6\b',                           'tab'),      # '6' misread as 'b'
    (r'\bc0\b',                            'co'),       # '0' misread as 'o' in words
    (r'(\d)\s+(mg|ml|mcg|g|iu)\b',        r'\1\2'),    # join "500 mg" → "500mg"
    (r'\s{2,}',                            ' '),        # collapse double spaces
    (r'(?<=[a-z])1(?=[a-z])',              'l'),        # '1' inside letters → 'l'
    (r'(?<=[a-z])0(?=[a-z])',              'o'),        # '0' inside letters → 'o'
]

def normalize_ocr_text(text: str) -> str:
    """
    Fix the most common OCR errors that appear in handwritten prescription text.
    Applied to produce `cleaned_text` from the raw OCR output.
    """
    for pattern, replacement in _OCR_FIXES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text.strip()


# ── Crop helper ────────────────────────────────────────────────────────────────

def _safe_crop(img_np: np.ndarray, bbox) -> np.ndarray:
    """
    Extract a padded crop from an EasyOCR bounding box.
    Padding gives TrOCR a few pixels of context around each word.
    """
    (tl, tr, br, bl) = bbox
    x1 = max(int(tl[0]) - CROP_PADDING, 0)
    y1 = max(int(tl[1]) - CROP_PADDING, 0)
    x2 = min(int(br[0]) + CROP_PADDING, img_np.shape[1])
    y2 = min(int(br[1]) + CROP_PADDING, img_np.shape[0])
    return img_np[y1:y2, x1:x2]


# ── Main extraction function ───────────────────────────────────────────────────

def extract_prescription_text(image_bytes: bytes) -> dict:
    """
    Hybrid pipeline:
      1. Preprocess the image (deskew, denoise, binarize).
      2. EasyOCR detects all text regions with bounding boxes.
      3. High-confidence regions (>= HANDWRITING_CONF_THRESHOLD) are kept as-is.
      4. Low-confidence regions are cropped and batch-forwarded to TrOCR.
      5. The combined text is cleaned and returned with per-word confidence data.

    Returns:
      {
        "raw_text":         str,   – unmodified concatenation of OCR results
        "cleaned_text":     str,   – normalized/fixed version of raw_text
        "word_confidences": list   – [{"word": str, "confidence": float, "source": str}]
      }
    """
    if model is None or reader is None:
        return {"error": "OCR Engines are offline.", "raw_text": "", "cleaned_text": ""}

    try:
        # ── 1. Load & preprocess ───────────────────────────────────────────────
        image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np = np.array(image_pil)
        img_np = preprocess_image(img_np)
        logger.info("Image preprocessing complete.")

        # ── 2. EasyOCR structural scan ─────────────────────────────────────────
        logger.info("Running EasyOCR detection scan...")
        detection_results = reader.readtext(img_np)

        # Separate high/low confidence detections
        final_text = [None] * len(detection_results)
        word_confidences = []

        low_conf_crops = []    # PIL images to batch through TrOCR
        low_conf_indices = []  # their positions in final_text

        for i, (bbox, easy_text, conf) in enumerate(detection_results):
            word_confidences.append({
                "word": easy_text,
                "confidence": round(conf, 3),
                "source": "easyocr"
            })

            if conf >= HANDWRITING_CONF_THRESHOLD:
                # Clear, reliable text – keep directly
                final_text[i] = easy_text
            else:
                # Low-confidence handwriting – queue for TrOCR
                try:
                    crop = _safe_crop(img_np, bbox)
                    if crop.size == 0 or crop.shape[0] == 0 or crop.shape[1] == 0:
                        final_text[i] = easy_text
                    else:
                        low_conf_crops.append(Image.fromarray(crop))
                        low_conf_indices.append(i)
                        final_text[i] = easy_text  # fallback in case TrOCR fails
                except Exception as crop_err:
                    logger.warning(f"Crop error at index {i}: {crop_err}")
                    final_text[i] = easy_text

        # ── 3. Batched TrOCR inference ─────────────────────────────────────────
        if low_conf_crops and processor is not None:
            try:
                logger.info(f"Running TrOCR on {len(low_conf_crops)} low-confidence crops (batched)...")
                pixel_values = processor(
                    low_conf_crops, return_tensors="pt"
                ).pixel_values
                gen_ids = model.generate(pixel_values, max_length=64)
                trocr_results = processor.batch_decode(gen_ids, skip_special_tokens=True)

                for idx, trocr_text in zip(low_conf_indices, trocr_results):
                    final_text[idx] = trocr_text.strip() or final_text[idx]
                    # Update the confidence entry for this word
                    word_confidences[idx]["source"] = "trocr"
                    word_confidences[idx]["word"] = final_text[idx]

            except Exception as batch_err:
                logger.error(f"TrOCR batch inference failed: {batch_err}")
                # final_text already has EasyOCR fallbacks in place

        # ── 4. Combine & clean ─────────────────────────────────────────────────
        combined_text = " ".join(t for t in final_text if t)
        cleaned = normalize_ocr_text(combined_text)

        logger.info("Hybrid OCR pipeline complete.")
        return {
            "raw_text": combined_text,
            "cleaned_text": cleaned,
            "word_confidences": word_confidences
        }

    except Exception as e:
        logger.error(f"Hybrid Pipeline Fault: {e}")
        return {"error": str(e), "raw_text": "", "cleaned_text": ""}
