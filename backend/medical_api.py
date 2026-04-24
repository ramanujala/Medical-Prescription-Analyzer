import urllib.request
import urllib.parse
import json
import logging

logger = logging.getLogger(__name__)

# Native Local Registry for Indian Regional Medical Brands
# Now expanded with "Uses" and "Suggestions" for clinical transparency.
INDIAN_DRUG_REGISTRY = {

    # ── Pain, Inflammation & Spasms ───────────────────────────────────────────
    "dolo": {
        "status": "safe",
        "uses": "Fever and mild to moderate body pain.",
        "side_effects": ["Mild nausea", "Skin rash (rare)"],
        "warnings": ["Do not exceed 4000mg/day to avoid liver damage."],
        "suggestion": "Take after food. Monitor temperature every 4-6 hours."
    },
    "calpol": {
        "status": "safe",
        "uses": "Childhood fever, teething pain, and adult fever.",
        "side_effects": ["Nausea", "Lethargy"],
        "warnings": ["Hepatotoxicity risk if used continuously at high doses."],
        "suggestion": "Keep hydrated. Do not mix with other paracetamol brands."
    },
    "combiflam": {
        "status": "restricted",
        "uses": "Muscle pain, dental pain, and inflammation.",
        "side_effects": ["Gastric irritation", "Abdominal pain", "Dizziness"],
        "warnings": ["Ibuprofen + Paracetamol: High risk of GI ulcers."],
        "suggestion": "Strictly take after a full meal. Avoid if you have stomach ulcers."
    },
    "zerodol p": {
        "status": "restricted",
        "uses": "Acute inflammatory pain, arthritis, and post-surgery pain.",
        "side_effects": ["Heartburn", "Stomach pain", "Diarrhea"],
        "warnings": ["Aceclofenac + Paracetamol: Potent NSAID. Avoid in cardiovascular disease."],
        "suggestion": "Use for the shortest duration possible. Protect stomach with an antacid if needed."
    },
    "meftal spas": {
        "status": "safe",
        "uses": "Menstrual cramps and abdominal muscle spasms.",
        "side_effects": ["Dizziness", "Dry mouth", "Sleepiness"],
        "warnings": ["Used for menstrual/abdominal cramps."],
        "suggestion": "Take at the onset of pain. Avoid driving if feeling dizzy."
    },

    # ── Antibiotics ─────────────────────────────────────────────────────────────
    "augmentin": {
        "status": "restricted",
        "uses": "Bacterial infections of throat, ear, and sinus.",
        "side_effects": ["Diarrhea", "Vaginal itching", "Stomach upset"],
        "warnings": ["Amoxycillin + Clavulanic Acid. Penicillin allergy risk."],
        "suggestion": "Complete the full 5-7 day course even if symptoms disappear early."
    },
    "azithral": {
        "status": "restricted",
        "uses": "Typhoid, respiratory infections, and skin infections.",
        "side_effects": ["Vomiting", "Loose motions", "Palpitations (rare)"],
        "warnings": ["Long-acting antibiotic. Do not take with antacids."],
        "suggestion": "Usually taken once daily at the same time. Maintain high water intake."
    },
    "taxim o": {
        "status": "restricted",
        "uses": "Bronchitis and urinary tract infections (UTI).",
        "side_effects": ["Indigestion", "Nausea", "Flatulence"],
        "warnings": ["Cefixime. Avoid in cephalosporin allergy."],
        "suggestion": "Take with or after food. Space doses evenly throughout the day."
    },
    "clavam": {
        "status": "restricted",
        "uses": "Deep bacterial infections and dental abscesses.",
        "side_effects": ["Loose stools", "Nausea", "Oral thrush"],
        "warnings": ["Potent combination antibiotic. High risk of diarrhea."],
        "suggestion": "Consider taking a probiotic alongside to balance gut health."
    },

    # ── Cough, Cold & GI ──────────────────────────────────────────────────────
    "grilinctus": {
        "status": "safe",
        "uses": "Dry cough and throat irritation.",
        "side_effects": ["Drowsiness", "Mild nausea"],
        "warnings": ["Cough suppressant. Avoid heavy machinery."],
        "suggestion": "Best taken before bedtime for a restful sleep. Avoid cold water."
    },
    "pantocid": {
        "status": "safe",
        "uses": "Acidity, GERD, and stomach ulcers.",
        "side_effects": ["Headache", "Abdominal pain"],
        "warnings": ["Proton Pump Inhibitor (Pantoprazole)."],
        "suggestion": "Must be taken 30-40 minutes BEFORE breakfast on an empty stomach."
    },
    "pantocid dsr": {
        "status": "safe",
        "uses": "Acid reflux accompanied by nausea or bloating.",
        "side_effects": ["Dry mouth", "Headache"],
        "warnings": ["Pantoprazole + Domperidone. Avoid in heart rhythm issues."],
        "suggestion": "Take early morning. Avoid lying down immediately after meals."
    },
    "zincovit": {
        "status": "safe",
        "uses": "Multivitamin for immunity and recovery.",
        "side_effects": ["Mild metallic taste", "Nausea"],
        "warnings": ["Multivitamin + Zinc. Safe for daily use."],
        "suggestion": "Take after a meal for better absorption of fat-soluble vitamins."
    },
}

def fetch_drug_details(drug_name: str) -> dict:
    clean_name = drug_name.strip().lower()
    
    if clean_name in INDIAN_DRUG_REGISTRY:
        reg = INDIAN_DRUG_REGISTRY[clean_name]
        return {
            "drug_name": drug_name.title(),
            "status": reg["status"],
            "uses": reg["uses"],
            "side_effects": reg["side_effects"],
            "warnings": reg["warnings"],
            "suggestion": reg["suggestion"]
        }
        
    query = f'openfda.generic_name:"{clean_name}"'
    encoded_query = urllib.parse.quote(query)
    url = f"https://api.fda.gov/drug/label.json?search={encoded_query}&limit=1"
    
    result = {
        "drug_name": drug_name.title(),
        "status": "safe", 
        "uses": "General Medication",
        "side_effects": [],
        "warnings": [],
        "suggestion": "Follow your doctor's exact instructions."
    }
    
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            if "results" in data and len(data["results"]) > 0:
                drug_data = data["results"][0]
                if "indications_and_usage" in drug_data:
                    result["uses"] = drug_data["indications_and_usage"][0][:150] + "..."
                if "adverse_reactions" in drug_data:
                    result["side_effects"] = [s.strip() + "." for s in drug_data["adverse_reactions"][0].split('.') if len(s.strip()) > 5][:3]
                if "boxed_warning" in drug_data:
                    result["warnings"] = [s.strip() + "." for s in drug_data["boxed_warning"][0].split('.') if len(s.strip()) > 5][:2]
                    result["status"] = "restricted"
    except Exception as e:
        logger.error(f"FDA API error: {e}")
        result["status"] = "unknown"
        result["warnings"] = ["Regional drug data not found."]
        
    return result
