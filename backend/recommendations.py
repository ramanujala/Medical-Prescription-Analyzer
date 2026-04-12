"""
recommendations.py — Alternative drug recommendation engine.

Triggered for any drug whose status is 'restricted', 'unknown', or 'unsafe',
or that appears in ALTERNATIVE_DB regardless of status.
"""

ALTERNATIVE_DB = {

    # ── NSAIDs & Pain ──────────────────────────────────────────────────────────
    "ibuprofen": {
        "alternative": ["Acetaminophen", "Naproxen"],
        "reason": "Lower gastrointestinal irritation and renal risk profile."
    },
    "diclofenac": {
        "alternative": ["Acetaminophen", "Topical NSAIDs"],
        "reason": "Significantly lower systemic cardiovascular side effect risks."
    },
    "enzoflam": {
        "alternative": ["Dolo 650", "Calpol"],
        "reason": "Pure paracetamol avoids the Diclofenac GI bleeding and cardiovascular risk."
    },
    "combiflam": {
        "alternative": ["Dolo 650", "Calpol"],
        "reason": "Single-agent paracetamol eliminates the ibuprofen-related GI ulcer risk."
    },
    "voveran": {
        "alternative": ["Acetaminophen", "Tramadol (physician-supervised)"],
        "reason": "Avoids systemic NSAID cardiovascular and GI side effects."
    },

    # ── Opioids & Controlled Substances ───────────────────────────────────────
    "tramadol": {
        "alternative": ["Acetaminophen", "Ibuprofen"],
        "reason": "Non-opioid options carry zero dependency and tolerance risk."
    },
    "codeine": {
        "alternative": ["Acetaminophen", "NSAIDs"],
        "reason": "Removes risk of respiratory depression and opioid addiction."
    },

    # ── Anxiolytics & Sedatives ────────────────────────────────────────────────
    "lorazepam": {
        "alternative": ["Buspirone", "Hydroxyzine", "Melatonin"],
        "reason": "Lower abuse potential and avoids severe withdrawal syndromes."
    },
    "alprazolam": {
        "alternative": ["Buspirone", "SSRIs"],
        "reason": "Non-benzodiazepine alternatives dramatically reduce dependency over time."
    },

    # ── Anticoagulants ─────────────────────────────────────────────────────────
    "warfarin": {
        "alternative": ["Apixaban", "Rivaroxaban"],
        "reason": "Direct oral anticoagulants (DOACs) require less monitoring and carry lower intracranial bleeding risk."
    },
    "ecosprin": {
        "alternative": ["Clopidogrel (physician-supervised)", "Ticagrelor"],
        "reason": "Newer antiplatelets have a more predictable bleeding profile. Switch only under cardiology guidance."
    },

    # ── Steroids ───────────────────────────────────────────────────────────────
    "prednisone": {
        "alternative": ["Non-steroidal anti-inflammatories", "Targeted Biologics"],
        "reason": "Systemic corticosteroids have broad immunosuppression and metabolic side effects."
    },
    "candid b": {
        "alternative": ["Plain Clotrimazole cream (Candid)", "Ketoconazole cream"],
        "reason": "Antifungal-only creams avoid the risks of topical steroid skin thinning and secondary infection."
    },

    # ── Antibiotics ────────────────────────────────────────────────────────────
    "augmentin": {
        "alternative": ["Azithromycin", "Doxycycline"],
        "reason": "Narrower-spectrum alternatives reduce risk of Clostridioides difficile and resistance selection."
    },
    "azithral": {
        "alternative": ["Amoxicillin", "Doxycycline"],
        "reason": "Narrower spectrum when azithromycin resistance is a concern. Use based on culture sensitivity."
    },
    "cifran": {
        "alternative": ["Nitrofurantoin (UTI)", "Trimethoprim-Sulfamethoxazole"],
        "reason": "Reserves fluoroquinolones, reducing systemic tendon/CNS side effect exposure."
    },

    # ── Respiratory ────────────────────────────────────────────────────────────
    "asthalin": {
        "alternative": ["Formoterol (long-acting)", "Budesonide inhaler (controller)"],
        "reason": "Long-acting bronchodilators and inhaled steroids provide sustained control vs. short-acting rescue overuse."
    },
}


def get_alternatives(drug_name: str, drug_status: str) -> dict | None:
    """
    Returns an alternative recommendation if the drug is restricted/unsafe/unknown,
    or if it has an entry in ALTERNATIVE_DB regardless of its status.

    Returns:
      {
        "original":    str,
        "alternative": [str, ...],
        "reason":      str
      }
      or None if no recommendation applies.
    """
    clean_name = drug_name.lower().strip()

    should_recommend = (
        drug_status in ("restricted", "unsafe", "unknown")
        or clean_name in ALTERNATIVE_DB
    )

    if not should_recommend:
        return None

    if clean_name in ALTERNATIVE_DB:
        record = ALTERNATIVE_DB[clean_name]
        return {
            "original":    drug_name.capitalize(),
            "alternative": record["alternative"],
            "reason":      record["reason"],
        }

    # Generic fallback for restricted/unknown drugs without a specific entry
    return {
        "original":    drug_name.capitalize(),
        "alternative": ["Consult physician for direct class alternatives."],
        "reason":      (
            f"Flagged as '{drug_status}' safety profile. "
            "A physician can recommend a safer equivalent within the same drug class."
        ),
    }
