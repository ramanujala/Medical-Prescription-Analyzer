import ocr_extractor
import nlp_pipeline
import medical_api
import recommendations


def process_prescription(image_bytes: bytes) -> dict:
    """
    End-to-End Prescription Analysis Pipeline.

    Flow:
      1. Image bytes received from the API layer.
      2. Hybrid OCR (EasyOCR + TrOCR) extracts and cleans text.
      3. NLP pipeline tokenises, classifies, and extracts structured entities.
      4. Drug profiles fetched from local Indian registry / OpenFDA.
      5. Recommendations engine supplies safer alternatives for flagged drugs.

    Returns:
      {
        "text":             str,        – cleaned OCR output
        "word_confidences": list,       – per-word confidence metadata
        "medicines":        [str, ...], – detected medicine names
        "analysis":         [dict, ...],– NLP extraction + FDA drug profiles
        "alternatives":     [dict, ...]
      }
    """

    # ── Step 2: OCR ────────────────────────────────────────────────────────────
    ocr_result = ocr_extractor.extract_prescription_text(image_bytes)
    extracted_text = ocr_result.get("cleaned_text", "")
    word_confidences = ocr_result.get("word_confidences", [])

    if "error" in ocr_result or not extracted_text.strip():
        return {
            "text": ocr_result.get("raw_text", ""),
            "word_confidences": word_confidences,
            "medicines": [],
            "analysis": [{"error": ocr_result.get("error", "No text detected")}],
            "alternatives": [],
        }

    # ── Step 3: NLP ────────────────────────────────────────────────────────────
    nlp_result = nlp_pipeline.analyze_prescription_text(extracted_text)
    medicines_list = nlp_result.get("medicines", [])

    analysis_data = []
    alternatives_data = []

    # Embed raw NLP entities as the first analysis entry
    analysis_data.append({
        "type": "nlp_extraction",
        "dosages_and_frequencies": nlp_result.get("dosage", []),
        "instructions_and_context": nlp_result.get("non_medical_terms", []),
    })

    # ── Steps 4 & 5: Drug lookup + Recommendations ─────────────────────────────
    for med in medicines_list:
        drug_profile = medical_api.fetch_drug_details(med)
        drug_profile["type"] = "fda_clearance"
        analysis_data.append(drug_profile)

        alt = recommendations.get_alternatives(
            drug_profile["drug_name"], drug_profile["status"]
        )
        if alt:
            alternatives_data.append(alt)

    return {
        "text": extracted_text,
        "word_confidences": word_confidences,
        "medicines": medicines_list,
        "analysis": analysis_data,
        "alternatives": alternatives_data,
    }
