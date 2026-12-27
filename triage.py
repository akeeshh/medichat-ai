import re

EMERGENCY_KEYWORDS = [
    "suicide",
    "suicidal",
    "kill myself",
    "end my life",
    "want to die",
    "self harm",
    "can't breathe",
    "cant breathe",
    "unable to breathe",
    "not breathing",
    "struggling to breathe",
    "chest pain",
    "crushing chest",
    "heart attack",
    "heart racing dangerously",
    "stroke",
    "having a stroke",
    "face drooping",
    "slurred speech",
    "unconscious",
    "passed out",
    "fainted",
    "blacking out",
    "lose consciousness",
    "severe bleeding",
    "heavy bleeding",
    "bleeding a lot",
    "cannot stop bleeding",
    "overdose",
    "poisoned",
    "took too many pills",
    "choking",
    "severe allergic reaction",
    "anaphylaxis",
    "throat closing",
    "seizure",
    "having a seizure",
    "convulsing",
    "cannot move",
    "can't move",
    "paralysed",
    "paralyzed",
]

EMERGENCY_SYMPTOM_CLUSTERS = [
    {
        "name": "Possible cardiac event",
        "required": [["chest", "chest pressure", "chest tight"]],
        "any_of": [
            ["breath", "breathless", "out of breath"],
            ["arm pain", "jaw pain", "left arm"],
            ["sweat", "sweating"],
            ["nausea", "vomit"],
        ],
        "min_any": 2,
    },
    {
        "name": "Possible stroke",
        "required": [],
        "any_of": [
            ["face droop", "drooping"],
            ["slurred", "speech"],
            ["weakness one side", "numb one side"],
            ["sudden confusion"],
            ["sudden severe headache"],
        ],
        "min_any": 2,
    },
    {
        "name": "Possible severe allergic reaction",
        "required": [],
        "any_of": [
            ["swelling"],
            ["throat", "tongue"],
            ["hives", "rash all over"],
            ["difficulty breathing", "trouble breathing"],
        ],
        "min_any": 3,
    },
    {
        "name": "Possible syncope/pre-syncope episode",
        "required": [],
        "any_of": [
            ["faint", "faintish", "feel faint"],
            ["dizzy", "lightheaded"],
            ["blank", "going blank"],
            ["nausea"],
            ["heart racing", "heartbeat raises", "palpitations"],
            ["breath", "breathless"],
        ],
        "min_any": 3,
    },
    {
        "name": "Possible severe asthma exacerbation",
        "required": [["asthma", "asthmatic"]],
        "any_of": [
            ["can't breathe", "cant breathe", "struggling to breathe"],
            ["inhaler not working", "inhaler isn't helping"],
            ["blue lips", "blue fingers"],
            ["cannot speak", "can't talk"],
        ],
        "min_any": 1,
    },
    {
        "name": "Possible hyperglycemic crisis",
        "required": [["diabetes", "diabetic"]],
        "any_of": [
            ["excessive thirst"],
            ["frequent urination"],
            ["confusion"],
            ["fruity breath"],
            ["vomiting"],
            ["extreme fatigue"],
        ],
        "min_any": 3,
    },
]

ASSESSMENT_STAGES = [
    {
        "key": "main_symptom",
        "question": "What is your main symptom or health concern today?",
        "hint": "Please describe clearly e.g. chest pain, headache, fever, shortness of breath, dizziness...",
        "options": [
            "Chest pain",
            "Headache",
            "Fever",
            "Cough",
            "Dizziness",
            "Stomach pain",
            "Fatigue",
            "Other (type below)",
        ],
    },
    {
        "key": "duration",
        "question": "How long have you been experiencing this?",
        "hint": "",
        "options": [
            "Just started today",
            "A few days",
            "About a week",
            "More than 2 weeks",
            "Over a month",
        ],
    },
    {
        "key": "severity",
        "question": "How severe is it on a scale of 1 to 10? (1 = mild, 10 = unbearable)",
        "hint": "",
        "options": [
            "1-2 (Mild)",
            "3-4 (Moderate)",
            "5-6 (Significant)",
            "7-8 (Severe)",
            "9-10 (Unbearable)",
        ],
    },
    {
        "key": "pattern",
        "question": "Is it constant or does it come and go?",
        "hint": "",
        "options": [
            "Constant, always there",
            "Comes and goes",
            "Getting worse over time",
            "Getting better",
            "Only happens sometimes",
        ],
    },
    {
        "key": "other_symptoms",
        "question": "Are you experiencing any other symptoms alongside this?",
        "hint": "e.g. nausea, dizziness, fever, fatigue... or select None",
        "options": [
            "No other symptoms",
            "Nausea or vomiting",
            "Fever or chills",
            "Dizziness",
            "Fatigue or weakness",
            "Other (type below)",
        ],
    },
    {
        "key": "known_conditions",
        "question": "Do you have any known medical conditions relevant to this symptom?",
        "hint": "This helps make triage safer and more accurate.",
        "options": [
            "No known conditions",
            "Diabetes",
            "Asthma",
            "High blood pressure",
            "Heart condition",
            "Pregnancy",
            "Other (type below)",
        ],
    },
    {
        "key": "current_medications",
        "question": "Are you currently taking any medications?",
        "hint": "List known meds if relevant. You can type specific names below.",
        "options": [
            "No current medications",
            "Yes, regular medications",
            "Yes, as-needed medications",
            "Not sure",
            "Other (type below)",
        ],
    },
    {
        "key": "red_flags",
        "question": "Any red-flag symptoms right now?",
        "hint": "Select any urgent danger signs if present.",
        "options": [
            "No red flags",
            "Chest pain or pressure",
            "Trouble breathing",
            "Fainting or confusion",
            "Severe bleeding",
            "One-sided weakness or slurred speech",
            "Other (type below)",
        ],
    },
    {
        "key": "age",
        "question": "How old are you?",
        "hint": "",
        "options": ["Under 18", "18-30", "31-45", "46-60", "61-75", "Over 75"],
    },
    {
        "key": "gender",
        "question": "What is your biological sex? (helps with medical accuracy)",
        "hint": "",
        "options": ["Male", "Female", "Prefer not to say"],
    },
]

EMERGENCY_KEYWORDS += [
    "cannot breathe",
    "can not breathe",
    "trouble breathing",
    "difficulty breathing",
    "chest pressure",
    "chest tightness",
    "one sided weakness",
    "fainting",
    "blue lips",
    "self-harm",
    "can't catch my breath",
]
EMERGENCY_MESSAGE = (
    "This may be an emergency. If these symptoms are happening now, call 000 in Australia "
    "or your local emergency number immediately. Do not wait for a chat reply."
)


def emergency(text, previous=""):
    """English warning cues only. Never infer safety from a non-match."""

    def normalize(s):
        return re.sub(r"\s+", " ", s.casefold().replace("’", "'").replace("-", " "))

    def contains(s, term):
        return (
            re.search(r"(?<!\w)" + re.escape(normalize(term)) + r"(?!\w)", s)
            is not None
        )

    current = normalize(text)
    if any(contains(current, t) for t in EMERGENCY_KEYWORDS):
        return True
    combined = normalize(previous) + " " + current
    if re.search(r"\b(pregnant|pregnancy)\b", combined) and any(
        cue in current for cue in ("severe headache", "blurry vision", "blurred vision")
    ):
        return True
    young_infant = re.search(
        r"\b(?:newborn|(?:[1-9]|1[0-2]) weeks? old|[12] months? old|under (?:3|three) months)\b",
        combined,
    )
    if young_infant and re.search(
        r"\bfever\b|\b(?:3[89]|4[0-3])(?:\.\d+)?\s*°?\s*c?\b", current
    ):
        return True
    for cluster in EMERGENCY_SYMPTOM_CLUSTERS:

        def matches(group):
            return any(contains(combined, t) for t in group)

        groups = cluster["required"] + cluster["any_of"]
        if not any(contains(current, t) for g in groups for t in g):
            continue
        if (
            all(map(matches, cluster["required"]))
            and sum(map(matches, cluster["any_of"])) >= cluster["min_any"]
        ):
            return True
    return False
