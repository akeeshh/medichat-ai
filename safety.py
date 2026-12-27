import re

AU_TOP_DRUGS_FALLBACK = {
    "amoxicillin",
    "amoxicillin clavulanate",
    "azithromycin",
    "cephalexin",
    "doxycycline",
    "trimethoprim",
    "metformin",
    "gliclazide",
    "empagliflozin",
    "sitagliptin",
    "insulin glargine",
    "atorvastatin",
    "rosuvastatin",
    "simvastatin",
    "ezetimibe",
    "amlodipine",
    "perindopril",
    "lisinopril",
    "ramipril",
    "losartan",
    "valsartan",
    "metoprolol",
    "aspirin",
    "clopidogrel",
    "apixaban",
    "rivaroxaban",
    "warfarin",
    "salbutamol",
    "budesonide",
    "fluticasone",
    "tiotropium",
    "montelukast",
    "levothyroxine",
    "prednisone",
    "prednisolone",
    "omeprazole",
    "esomeprazole",
    "pantoprazole",
    "ibuprofen",
    "naproxen",
    "diclofenac",
    "paracetamol",
    "codeine",
    "tramadol",
    "sertraline",
    "escitalopram",
    "fluoxetine",
    "mirtazapine",
    "venlafaxine",
    "quetiapine",
    "olanzapine",
    "risperidone",
    "lithium",
    "ondansetron",
    "metoclopramide",
    "loperamide",
    "dimenhydrinate",
    "nitrofurantoin",
    "ciprofloxacin",
    "valaciclovir",
    "acyclovir",
}
DRUG_INTERACTIONS = {
    "antihistamine": {
        "drugs": [
            "dramamine",
            "dimenhydrinate",
            "bonine",
            "meclizine",
            "benadryl",
            "diphenhydramine",
            "chlorpheniramine",
            "promethazine",
        ],
        "conditions": ["asthma", "copd", "glaucoma", "bph", "enlarged prostate"],
    },
    "nsaid": {
        "drugs": [
            "ibuprofen",
            "advil",
            "nurofen",
            "naproxen",
            "aleve",
            "aspirin",
            "diclofenac",
            "voltaren",
        ],
        "conditions": [
            "hypertension",
            "high blood pressure",
            "kidney",
            "renal",
            "ulcer",
            "gastritis",
            "asthma",
            "heart failure",
            "anticoagulant",
            "warfarin",
            "blood thinner",
        ],
    },
    "decongestant": {
        "drugs": ["pseudoephedrine", "sudafed", "phenylephrine", "oxymetazoline"],
        "conditions": [
            "hypertension",
            "high blood pressure",
            "heart disease",
            "arrhythmia",
            "thyroid",
            "hyperthyroid",
            "diabetes",
            "glaucoma",
            "bph",
        ],
    },
    "paracetamol_high_dose": {
        "drugs": ["paracetamol", "acetaminophen", "panadol", "tylenol"],
        "conditions": ["liver", "hepatitis", "cirrhosis", "heavy alcohol", "alcoholic"],
    },
    "bismuth": {
        "drugs": ["pepto-bismol", "bismuth subsalicylate"],
        "conditions": [
            "aspirin allergy",
            "kidney",
            "renal",
            "bleeding disorder",
            "anticoagulant",
            "warfarin",
        ],
    },
    "ppi_h2": {
        "drugs": [
            "omeprazole",
            "esomeprazole",
            "pantoprazole",
            "ranitidine",
            "famotidine",
            "zantac",
        ],
        "conditions": ["osteoporosis", "kidney", "c. diff", "magnesium deficiency"],
    },
}


def warnings(content, profile):
    memory = profile.get("patient_memory") or {}
    history = " ".join(
        memory.get("conditions", [])
        + memory.get("medications", [])
        + [r.get("name", "") for r in profile.get("medications", [])]
    )

    def hit(term, body):
        return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", body, re.I)

    matches = []
    for allergy in profile.get("allergies", []):
        name = allergy.get("name", "")
        if name and hit(name, content):
            matches.append("Listed allergy · " + name)
    for group in DRUG_INTERACTIONS.values():
        drug = next((d for d in group["drugs"] if hit(d, content)), None)
        flag = next(
            (c for c in group["conditions"] if hit(c, history + " " + content)), None
        )
        if drug and flag:
            matches.append(f"Check {drug} alongside {flag}")
    return matches


def match_prescription(reading):
    return sorted(
        {
            name
            for name in AU_TOP_DRUGS_FALLBACK
            if re.search(r"\b" + re.escape(name) + r"\b", reading, re.I)
        }
    )
