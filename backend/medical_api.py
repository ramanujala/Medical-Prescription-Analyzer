import urllib.request
import urllib.parse
import json
import logging

logger = logging.getLogger(__name__)

# Native Local Registry for Indian Regional Medical Brands
# This bypasses the US-centric OpenFDA for highly localized prescriptions.
# NOTE: Keys are lowercase — the NLP pipeline reads them for medicine detection.
INDIAN_DRUG_REGISTRY = {

    # ── Pain & Fever ───────────────────────────────────────────────────────────
    "dolo": {
        "status": "safe",
        "side_effects": ["Mild nausea", "Allergic skin rash (rare cases)"],
        "warnings": ["Do not exceed 4000 mg/day — acute liver failure risk."]
    },
    "calpol": {
        "status": "safe",
        "side_effects": ["Mild indigestion", "Lethargy"],
        "warnings": ["Hepatotoxicity risk at continuous high doses."]
    },
    "crocin": {
        "status": "safe",
        "side_effects": ["Nausea", "Stomach upset"],
        "warnings": ["Liver damage risk with prolonged use alongside alcohol."]
    },
    "combiflam": {
        "status": "restricted",
        "side_effects": ["Gastric irritation", "Nausea", "Dizziness"],
        "warnings": ["Contains Ibuprofen + Paracetamol: GI ulcer risk.", "Avoid in renal or hepatic impairment."]
    },
    "enzoflam": {
        "status": "restricted",
        "side_effects": ["Nausea", "Stomach pain", "Indigestion", "Heartburn"],
        "warnings": ["Contains Diclofenac: High GI bleeding risk.", "Not for patients with asthma.", "Paracetamol toxicity risk if overdosed."]
    },
    "voveran": {
        "status": "restricted",
        "side_effects": ["Abdominal pain", "Headache", "Fluid retention"],
        "warnings": ["NSAIDs increase risk of cardiovascular events.", "Avoid in last trimester of pregnancy."]
    },

    # ── Antibiotics ────────────────────────────────────────────────────────────
    "augmentin": {
        "status": "restricted",
        "side_effects": ["Diarrhea", "Oral or vaginal thrush", "Skin rash"],
        "warnings": ["Schedule H Antibiotic — complete the full course.", "High C. difficile-associated diarrhea risk.", "Penicillin allergy contraindication."]
    },
    "azithral": {
        "status": "restricted",
        "side_effects": ["Abdominal pain", "Nausea", "Vomiting"],
        "warnings": ["Antibiotic resistance risk if misused.", "Rare anaphylaxis possible."]
    },
    "cifran": {
        "status": "restricted",
        "side_effects": ["Nausea", "Diarrhea", "Headache", "Tendon pain"],
        "warnings": ["Fluoroquinolone: tendon rupture risk, especially in elderly.", "Avoid with antacids/calcium — reduces absorption."]
    },
    "taxim o": {
        "status": "restricted",
        "side_effects": ["Stomach upset", "Diarrhea", "Skin rash"],
        "warnings": ["Third-generation cephalosporin — complete the full course.", "Penicillin cross-allergy possible."]
    },
    "mox": {
        "status": "restricted",
        "side_effects": ["Skin rash", "Diarrhea", "Stomach cramps"],
        "warnings": ["Amoxicillin-based antibiotic — penicillin allergy warning.", "Do not use for viral infections."]
    },

    # ── Antacids & GI ──────────────────────────────────────────────────────────
    "pan d": {
        "status": "safe",
        "side_effects": ["Diarrhea", "Headache", "Dry mouth", "Mild dizziness"],
        "warnings": ["Long-term use may cause bone fracture risk.", "May interact with Ketoconazole."]
    },
    "rantac": {
        "status": "safe",
        "side_effects": ["Headache", "Constipation", "Diarrhea"],
        "warnings": ["Discontinue if severe stomach pain occurs.", "May mask symptoms of gastric malignancy."]
    },
    "omez": {
        "status": "safe",
        "side_effects": ["Nausea", "Diarrhea", "Stomach pain", "Headache"],
        "warnings": ["Long-term use linked to magnesium deficiency and bone fractures."]
    },
    "gelusil": {
        "status": "safe",
        "side_effects": ["Constipation", "Chalky taste"],
        "warnings": ["Do not use for more than 2 weeks without medical advice."]
    },
    "cremaffin": {
        "status": "safe",
        "side_effects": ["Mild cramping", "Diarrhea with high doses"],
        "warnings": ["Laxative — not for long-term constipation management without supervision."]
    },

    # ── Antihistamines & Respiratory ───────────────────────────────────────────
    "allegra": {
        "status": "safe",
        "side_effects": ["Drowsiness", "Headache", "Dry throat"],
        "warnings": ["Avoid fruit juices (apple, orange, grapefruit) within 1–2 hours — reduces absorption."]
    },
    "cetirizine": {
        "status": "safe",
        "side_effects": ["Drowsiness", "Dry mouth", "Headache"],
        "warnings": ["Do not operate machinery if drowsiness occurs."]
    },
    "asthalin": {
        "status": "restricted",
        "side_effects": ["Tremors", "Palpitations", "Headache", "Muscle cramps"],
        "warnings": ["Beta-2 agonist inhaler — overuse can cause paradoxical bronchospasm.", "Not a substitute for anti-inflammatory therapy in asthma."]
    },
    "sinarest": {
        "status": "safe",
        "side_effects": ["Drowsiness", "Dry mouth", "Blurred vision"],
        "warnings": ["Contains antihistamine — avoid driving.", "Do not use with other paracetamol-containing drugs."]
    },

    # ── Diabetes & Cardiac ─────────────────────────────────────────────────────
    "glycomet": {
        "status": "safe",
        "side_effects": ["Nausea", "Stomach upset", "Lactic acidosis (rare)"],
        "warnings": ["Metformin-based: suspend before iodinated contrast procedures.", "Monitor renal function regularly."]
    },
    "telma": {
        "status": "safe",
        "side_effects": ["Dizziness", "Headache", "Back pain"],
        "warnings": ["ARB — do not use in pregnancy (teratogenic).", "Monitor potassium levels."]
    },
    "ecosprin": {
        "status": "restricted",
        "side_effects": ["GI irritation", "Bleeding", "Bruising"],
        "warnings": ["Antiplatelet — significant bleeding risk with NSAIDs.", "Avoid in dengue fever — increases haemorrhagic risk."]
    },

    # ── Vitamins & Supplements ─────────────────────────────────────────────────
    "shelcal": {
        "status": "safe",
        "side_effects": ["Constipation", "Nausea", "Hypercalcaemia (at excess)"],
        "warnings": ["Take with food to reduce GI upset.", "Avoid excess dosing — hypercalcaemia risk."]
    },
    "becosules": {
        "status": "safe",
        "side_effects": ["Yellow urine (riboflavin effect)", "Mild GI discomfort"],
        "warnings": ["Multivitamin — urine discolouration is normal and harmless."]
    },
    "neurobion forte": {
        "status": "safe",
        "side_effects": ["Peripheral sensory neuropathy with excessive B6 (only at very high doses)"],
        "warnings": ["B-complex supplement — safe at prescribed doses."]
    },

    # ── Topical / Oral ─────────────────────────────────────────────────────────
    "hexigel": {
        "status": "safe",
        "side_effects": ["Taste alteration", "Surface tooth staining", "Minor mucosal irritation"],
        "warnings": ["Topical oral use only — do not swallow.", "Avoid contact with eyes and ears."]
    },
    "candid b": {
        "status": "restricted",
        "side_effects": ["Skin burning", "Itching", "Skin thinning with prolonged use"],
        "warnings": ["Contains Beclomethasone steroid — do not apply for more than 2 weeks continuously.", "Not for use on face or broken skin."]
    },
}

def fetch_drug_details(drug_name: str) -> dict:
    """
    Fetch drug details using a Hybrid API approach:
    1. Checks the native Indian Drug Registry interceptor.
    2. Falls back to the US OpenFDA API for global generics.
    """
    clean_name = drug_name.strip().lower()
    
    # --- 1. LOCAL INDIAN REGISTRY INTERCEPTOR ---
    if clean_name in INDIAN_DRUG_REGISTRY:
        reg = INDIAN_DRUG_REGISTRY[clean_name]
        logger.info(f"Target found in Regional Registry: {clean_name}")
        return {
            "drug_name": drug_name.capitalize(),
            "status": reg["status"],
            "side_effects": reg["side_effects"],
            "warnings": reg["warnings"]
        }
        
    # --- 2. US OPENFDA FALLBACK ---
    query = f'openfda.generic_name:"{clean_name}" openfda.brand_name:"{clean_name}"'
    encoded_query = urllib.parse.quote(query)
    url = f"https://api.fda.gov/drug/label.json?search={encoded_query}&limit=1"
    
    result = {
        "drug_name": drug_name.capitalize(),
        "status": "safe", 
        "side_effects": [],
        "warnings": []
    }
    
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            
            if "results" in data and len(data["results"]) > 0:
                drug_data = data["results"][0]
                
                # Fetch side effects
                if "adverse_reactions" in drug_data:
                    raw_reactions = drug_data["adverse_reactions"][0]
                    split_reactions = [s.strip() + "." for s in raw_reactions.split('.') if len(s.strip()) > 5]
                    result["side_effects"] = split_reactions[:4]
                else:
                    result["side_effects"] = ["Specific adverse reactions not strictly documented in snippet."]

                # Fetch Warnings
                if "boxed_warning" in drug_data:
                    raw_boxed = drug_data["boxed_warning"][0]
                    result["warnings"] = [s.strip() + "." for s in raw_boxed.split('.') if len(s.strip()) > 5][:3]
                    result["status"] = "restricted"
                elif "warnings" in drug_data:
                    raw_warnings = drug_data["warnings"][0]
                    result["warnings"] = [s.strip() + "." for s in raw_warnings.split('.') if len(s.strip()) > 5][:3]
                else:
                    result["warnings"] = ["No major warnings prominently listed."]
                    
    except urllib.error.HTTPError as e:
        if e.code == 404:
            result["status"] = "unknown"
            result["warnings"] = ["Regional drug not found in FDA/Indian databases. Consult a local physician."]
            result["side_effects"] = ["Unknown Pharmacology"]
        else:
            logger.error(f"FDA API HTTP error: {e}")
            result["status"] = "unknown"
            result["warnings"] = ["OpenFDA API Error."]
    except Exception as e:
        logger.error(f"FDA API error: {e}")
        result["status"] = "unknown"
        result["warnings"] = ["Network error reaching pharmacology databases."]
        
    return result
