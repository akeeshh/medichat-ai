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

    current = normalize(reported(text))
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


URGENT_KEYWORDS = [
    "severe pain",
    "worst pain",
    "intense pain",
    "unbearable pain",
    "high fever",
    "fever over 39",
    "fever 40",
    "very high temperature",
    "vomiting blood",
    "blood in stool",
    "blood in urine",
    "coughing up blood",
    "cannot keep anything down",
    "can't keep food down",
    "severe dehydration",
    "haven't urinated in",
    "no urine for",
    "severe headache that won't go",
    "thunderclap headache",
    "vision changes",
    "double vision",
    "lost vision",
    "new confusion",
    "disoriented",
    "very confused",
    "severe abdominal pain",
    "rigid abdomen",
    "rapid heartbeat",
    "racing heart for hours",
    "severe dizziness",
    "cannot stand",
    "broken bone",
    "deformed limb",
    "bone visible",
    "deep cut",
    "deep wound",
    "wound won't stop bleeding",
    "burn larger than",
    "blistering burn",
    "severe asthma attack",
    "wheezing badly",
    "severe panic",
    "cannot stop shaking",
    "pregnancy bleeding",
    "severe pregnancy pain",
]
CONCERN_KEYWORDS = [
    "fever for",
    "persistent fever",
    "fever won't go",
    "fever lasting",
    "headache for days",
    "persistent headache",
    "daily headaches",
    "cough for weeks",
    "persistent cough",
    "cough lasting",
    "rash spreading",
    "rash worse",
    "growing rash",
    "weight loss",
    "losing weight",
    "lost weight",
    "tired all the time",
    "exhausted constantly",
    "no energy for weeks",
    "trouble sleeping for",
    "insomnia for",
    "persistent pain",
    "pain for days",
    "pain getting worse",
    "frequent urination",
    "burning urination",
    "painful urination",
    "diarrhoea for",
    "diarrhea for",
    "constipation for",
    "swelling that won't",
    "lump that's growing",
    "new lump",
    "bleeding gums often",
    "easy bruising",
    "new mole",
    "mole changing",
    "changing mole",
    "irregular periods",
    "missed period",
    "anxious all the time",
    "feeling depressed",
    "low mood for weeks",
    "joint pain for",
    "stiff joints",
    "shortness of breath on stairs",
    "out of breath easily",
]


EMERGENCY_KEYWORDS += [
    "vomiting blood",
    "thunderclap headache",
    "sudden severe headache",
    "worst headache of my life",
    "sudden loss of vision",
    "sudden confusion",
    "severe asthma attack",
    "severe shortness of breath",
    "wound won't stop bleeding",
    "coughing up blood",
    "severe abdominal pain",
    "chest is tight",
    "difficulty talking and breathing",
    "trouble breathing",
    "can't catch my breath",
    "severe chest pressure",
    "face is drooping",
    "chest hurts",
    "can't get enough air",
]
URGENT_KEYWORDS += [
    "shortness of breath",
    "short of breath",
    "breathless",
    "wheezing",
    "severe headache",
    "dehydration",
    "severe symptoms",
]
LEVELS = {
    1: ("Emergency", EMERGENCY_MESSAGE),
    2: (
        "Urgent assessment",
        "Seek urgent medical assessment now. If severe or rapidly worsening, call emergency services.",
    ),
    3: ("Prompt review", "Contact a clinician today for advice on when to be seen."),
    4: (
        "Routine review",
        "Arrange a GP review for symptoms that continue or concern you. Seek urgent care if they worsen.",
    ),
    5: (
        "Monitoring",
        "For mild, improving symptoms, track changes and ask a clinician if unsure or symptoms persist.",
    ),
}


def score(tier, reason):
    label, step = LEVELS[tier]
    return dict(tier=tier, label=label, reason=reason, next_step=step)


def describe(result):
    return f"Urgency level {result['tier']} of 5 · {result['label']}\n{result['reason']}\n{result['next_step']}"


def reported(text):
    """Keep current symptoms even when a different symptom is denied."""
    text = text.casefold().replace("’", "'").replace("-", " ")
    return re.sub(
        r"\b(?:no|without|denies|don't have|do not have|haven't had|not experiencing)\s+(?:any\s+)?(?:chest pain|shortness of breath|trouble breathing|difficulty breathing|fever|cough|headache|pain|bleeding|nausea|dizziness|vomiting|rash)\b",
        " ",
        text,
    )


def assess_triage_tier(text, conversation_text="", memory=None, answers=None):
    import memory as facts

    answers = answers or {}
    current = reported(text)
    previous = reported(conversation_text)
    flags = answers.get("red_flags")
    if (flags and flags != "No red flags") or emergency(current, previous):
        return score(1, "A possible emergency warning sign was reported.")
    history = previous + " " + current
    severity = answers.get("severity", "")
    if re.match(r"^(?:[7-9]|10)\b", severity) or re.search(
        r"\b(?:[7-9]|10)\s*(?:/|out of)\s*10\b", current
    ):
        return score(2, "High reported severity.")
    for cue in URGENT_KEYWORDS:
        if re.search(r"\b" + re.escape(cue) + r"\b", current):
            return score(2, "Reported warning sign · " + cue)
    if re.search(
        r"\b(severe|unbearable|intense|excruciating|much worse|rapidly worsening)\b",
        current,
    ) and re.search(r"\b(?:" + facts.SYMPTOMS + r")\b", history):
        return score(2, "Severe or rapidly worsening symptoms.")
    if re.search(
        r"\b(?:what is|explain|define|what causes|how do i prevent)\b", current
    ) and not re.search(r"\b(?:i have|i feel|my|i am|i'm)\b", current):
        return None
    for cue in CONCERN_KEYWORDS:
        if re.search(r"\b" + re.escape(cue) + r"\b", current):
            return score(3, "Pattern needing review · " + cue)
    symptom = bool(
        answers.get("main_symptom")
        or re.search(r"\b(?:" + facts.SYMPTOMS + r")\b", current)
    )
    if not symptom and not (
        previous
        and re.search(
            r"\b(worse|worsening|persistent|improving|better|weeks|still)\b", current
        )
        and re.search(r"\b(?:" + facts.SYMPTOMS + r")\b", previous)
    ):
        return None
    if re.search(
        r"\b(?:getting worse|worsening|persistent|weeks|month[s]?|worse|spreading|for days)\b",
        current,
    ) or re.match(r"^5\b", severity):
        return score(3, "Symptoms are prolonged, worsening or significant.")
    if (memory or {}).get("conditions") and re.search(r"\b(new|different)\b", current):
        return score(3, "New symptoms alongside a previously reported condition.")
    mild = re.search(r"\b(mild|minor|slight)\b", current)
    if (
        mild
        and re.search(r"\b(improving|getting better|almost gone)\b", current)
        and not re.search(
            r"\b(fever|bleeding|pregnant|weakness|infant|baby|dizziness)\b", history
        )
    ):
        return score(5, "Symptoms described as mild and improving.")
    return score(
        4, "Symptoms reported. This limited check cannot exclude serious causes."
    )


def assessment_score(answers):
    body = " ".join(
        str(answers.get(k, ""))
        for k in (
            "main_symptom",
            "other_symptoms",
            "duration",
            "pattern",
            "severity",
            "known_conditions",
        )
    )
    return assess_triage_tier(body, answers=answers)
