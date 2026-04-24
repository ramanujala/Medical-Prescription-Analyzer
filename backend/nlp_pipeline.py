import spacy
import re
from difflib import get_close_matches
from spacy.cli import download
from medical_api import INDIAN_DRUG_REGISTRY

# ── spaCy model ────────────────────────────────────────────────────────────────
# en_core_web_md provides significantly better NER than the 'sm' variant.
def _load_spacy():
    for model_name in ("en_core_web_md", "en_core_web_sm"):
        try:
            return spacy.load(model_name)
        except OSError:
            pass
    print("Downloading spaCy model en_core_web_sm...")
    download("en_core_web_sm")
    return spacy.load("en_core_web_sm")

nlp = _load_spacy()

# ── Medicine vocabulary ────────────────────────────────────────────────────────
COMMON_MEDS = {
    # International generics
    "paracetamol", "amoxicillin", "ibuprofen", "metformin", "lisinopril",
    "atorvastatin", "azithromycin", "omeprazole", "albuterol", "gabapentin",
    "simvastatin", "hydrochlorothiazide", "sertraline", "losartan",
    "acetaminophen", "aspirin", "ciprofloxacin", "metoprolol",
    "pantoprazole", "prednisone", "diclofenac", "tramadol", "codeine",
    "lorazepam", "alprazolam", "warfarin",
    # OTC brand names
    "tylenol", "advil", "motrin", "aleve", "benadryl", "claritin", "zyrtec",
    "flonase", "mucinex", "robitussin", "nyquil", "dayquil", "sudafed",
    # Indian brands automatically pulled from registry
    *INDIAN_DRUG_REGISTRY.keys(),
}

# ── Extraction Patterns ───────────────────────────────────────────────────────
_LATIN_ABBREV_PATTERN = re.compile(
    r'\b(OD|BD|TDS|QID|SOS|PRN|HS|AC|PC|STAT|QHS|Q\d+H)\b', re.IGNORECASE
)
_INDIAN_SCHEDULE_PATTERN = re.compile(r'\b([01]-[01]-[01])\b')
_DOSAGE_AMOUNT_PATTERN = re.compile(
    r'\b(\d+(?:\.\d+)?\s*(?:mg|ml|g|mcg|iu|tablets?|capsules?|pills?|drops?))\b',
    re.IGNORECASE
)
_FREQUENCY_PATTERN = re.compile(
    r'\b(\d+\s*(?:times|x)\s*(?:a|per)?\s*(?:day|week|month)'
    r'|(?:twice|once|thrice)\s*(?:a|per)?\s*(?:day|week|month)'
    r'|every\s*\d*\s*(?:hours|hrs|days|mins?))\b',
    re.IGNORECASE
)
_RX_PREFIX_PATTERN = re.compile(
    r'\b(?:tab\.?|cap\.?|syp\.?|inj\.?|syr\.?|adv:?|oint\.?|susp\.?)\s+([a-zA-Z0-9\-]+)\b',
    re.IGNORECASE
)
_INSTRUCTION_PATTERN = re.compile(
    r'\b((?:after|before|with|without)\s+(?:food|meals?|water|milk|eating))\b',
    re.IGNORECASE
)


# ── Main analysis function ─────────────────────────────────────────────────────

def analyze_prescription_text(text: str) -> dict:
    """
    NLP pipeline for prescription text.
    Includes fuzzy matching against a drug registry to fix minor OCR mistakes.
    """
    doc = nlp(text)

    medicines: set[str] = set()
    dosage: set[str] = set()
    non_medical_terms: list[str] = []

    # ── 1. Token-level classification with Fuzzy Matching ─────────────────────
    for token in doc:
        if token.is_punct or token.is_space:
            continue

        word_lower = token.text.lower()

        # Check for exact or FUZZY medical terms
        match_candidates = get_close_matches(word_lower, COMMON_MEDS, n=1, cutoff=0.8)
        
        is_medical = (
            len(match_candidates) > 0
            or any(sub in word_lower for sub in
                   ["mg", "ml", "mcg", "tablet", "capsule", "pill", "dose", "iu", "tab", "cap"])
        )

        if is_medical:
            if match_candidates:
                medicines.add(match_candidates[0].capitalize())
            elif word_lower in COMMON_MEDS:
                # Fallback for exact match if fuzzy logic is narrow
                medicines.add(token.text.capitalize())
        else:
            if not token.is_stop:
                non_medical_terms.append(token.text)

    # ── 2. Prescription prefix detection ("Tab. Dolo 650") ────────────────────
    # Also apply fuzzy matching to prefix-based candidate words
    for match in _RX_PREFIX_PATTERN.finditer(text):
        candidate = match.group(1).lower()
        fuzzy_med = get_close_matches(candidate, COMMON_MEDS, n=1, cutoff=0.75)
        if fuzzy_med:
            medicines.add(fuzzy_med[0].capitalize())
        else:
            medicines.add(candidate.capitalize())

    # ── 3. Dosage amount extraction ────────────────────────────────────────────
    for match in _DOSAGE_AMOUNT_PATTERN.finditer(text):
        dosage.add(match.group(1).lower())

    # ── 4a. Frequency phrases ("twice a day", "every 8 hours") ────────────────
    for match in _FREQUENCY_PATTERN.finditer(text):
        dosage.add(match.group(1).lower())

    # ── 4b. Latin abbreviations (OD, BD, TDS, QID, SOS …) ────────────────────
    for match in _LATIN_ABBREV_PATTERN.finditer(text):
        dosage.add(match.group(1).upper())

    # ── 4c. Indian schedule notation (1-0-1, 0-0-1, 1-1-1) ───────────────────
    for match in _INDIAN_SCHEDULE_PATTERN.finditer(text):
        dosage.add(match.group(1))

    # ── 5. Instruction context phrases ────────────────────────────────────────
    for match in _INSTRUCTION_PATTERN.finditer(text):
        phrase = match.group(1).lower()
        if phrase not in non_medical_terms:
            non_medical_terms.append(phrase)

    return {
        "medicines": list(medicines),
        "dosage": list(dosage),
        "non_medical_terms": list(dict.fromkeys(non_medical_terms)),
    }
