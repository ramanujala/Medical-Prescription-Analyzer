"""
services.py — Thin delegation layer.

Previously this module contained a standalone EasyOCR reader that bypassed
the Hybrid TrOCR pipeline entirely. It is now a clean pass-through so that
all callers go through the same high-quality extraction and analysis path.
"""
from ocr_extractor import extract_prescription_text
from nlp_pipeline import analyze_prescription_text


def extract_text_from_image(image_bytes: bytes) -> str:
    """
    Extract text from a prescription image.
    Delegates to the full Hybrid OCR pipeline (EasyOCR + TrOCR).

    Returns the cleaned, normalised text string.
    """
    result = extract_prescription_text(image_bytes)
    return result.get("cleaned_text", "")


def analyze_prescription(text: str) -> dict:
    """
    Analyze prescription text through the NLP pipeline.
    Returns medicines, dosage, and contextual terms.
    """
    nlp_result = analyze_prescription_text(text)

    return {
        "original_text": text,
        "entities": {
            "medicines":     nlp_result.get("medicines", []),
            "dosages":       nlp_result.get("dosage", []),
            "instructions":  nlp_result.get("non_medical_terms", []),
        },
    }
