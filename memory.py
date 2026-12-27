"""Extract explicit patient statements. No assistant messages or file contents."""

import re
from datetime import date, timedelta

from dateutil.parser import parse

from database import new_id

CONDITIONS = r"asthma|(?:type [12] )?diabetes(?: mellitus)?|high blood pressure|hypertension|copd|eczema|epilepsy|arthritis|migraine[s]?|endometriosis|pcos|anemia|anaemia|hypothyroidism|hyperthyroidism|depression|anxiety|adhd|(?:chronic )?kidney disease|heart disease|heart failure|coeliac disease|celiac disease|ibs|osteoporosis|high cholesterol|atrial fibrillation|sleep apnoea|sleep apnea"
SYMPTOMS = r"\w*ache[s]?|pain|fever|cough(?:ing)?|rash|dizz(?:y|iness)|nause(?:a|ous)|vomiting|fatigue|tired(?:ness)?|exhausted|sore|soreness|weakness|swelling|swollen|cramps?|diarrh[oe]+a|constipation|itch(?:ing|y)|insomnia|trouble sleeping|chills|wheezing|palpitations|congestion|runny nose|shortness of breath|breathless|bleeding|tingling|numbness|bloating|sneezing|burning|hurts?"
DENY = re.compile(
    r"\b(no|not|never|none|without|don't|didn't|haven't|stopped|quit|used to|if|might|could|maybe|think|suspect|possible|possibly|unsure|example|fictional|imagine|hypothetical|test case|pretend|previously|formerly|resolved|denies|mother|father|mum|mom|dad|sister|brother|son|daughter|friend|partner|child|patient|family history|he|she|they|your)\b",
    re.I,
)
LEAD = re.compile(
    r"^(?:and |but )?(?:i(?:'m| am) (?:severely )?allergic to (?P<allergy>.+)|(?:my allergies (?:are|include)|i have an allergy to) (?P<allergies>.+)|i (?:currently |regularly |also )?(?:take|use|am taking|am on|was prescribed|have been taking) (?P<drug>.+)|i'm (?:taking|on) (?P<on>.+)|i (?:was diagnosed with|have been diagnosed with|live with|suffer from) (?P<diagnosis>.+)|(?:i (?:also |currently )?(?:have(?: had)?|feel|am feeling|experience|am experiencing|have been feeling|have been experiencing)|i've (?:had|been feeling)|i'm (?:feeling|experiencing)) (?P<reported>.+)|(?P<physical>my .+ hurts.*|i(?:'m| am) (?:dizzy|nauseous|tired|exhausted|vomiting|coughing).*))$",
    re.I,
)
KEYS = ("conditions", "symptoms", "medications", "allergies", "appointments")


def booked(clause, today):
    if not re.search(
        r"^(?:my .*?(?:appointment|visit)|i(?:'ve| have)? (?:booked|scheduled|have|got) |i'm seeing )",
        clause,
        re.I,
    ):
        return
    if not re.search(
        r"\b(?:appointment|visit|dentist|gp|doctor|clinic|hospital|physio|dr|specialist|cardiologist|dermatologist|scan|checkup)\b",
        clause,
        re.I,
    ):
        return
    match = re.search(
        r"\b(tomorrow|today|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|(?:next )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|\d{1,2} [a-z]{3,9}(?: \d{4})?|[a-z]{3,9} \d{1,2}(?:,? \d{4})?)\b",
        clause,
        re.I,
    )
    if not match:
        return
    when = match[1].lower()
    try:
        if when in ("today", "tomorrow"):
            day = today + timedelta(days=int(when == "tomorrow"))
        elif when.endswith("day"):
            dow = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"].index(
                when.split()[-1][:3]
            )
            day = today + timedelta(days=(dow - today.weekday()) % 7 or 7)
        elif "-" in when:
            day = date.fromisoformat(when)
        else:
            day = parse(when, dayfirst=True, default=parse(str(today))).date()
    except (ValueError, OverflowError):
        return
    if day < today:
        return
    iso = day.isoformat()
    t = re.search(
        r"\b(\d{1,2})(?::([0-5]\d))?\s*(am|pm)\b|\b([01]?\d|2[0-3]):([0-5]\d)\b",
        clause,
        re.I,
    )
    if t:
        h = int(t[1] or t[4])
        if t[3]:
            if not 1 <= h <= 12:
                return
            h = h % 12 + 12 * int(t[3].lower() == "pm")
        iso += f"T{h:02}:{t[2] or t[5] or '00'}"
    label = re.sub(
        r"^(i(?:'ve| have)? (booked|scheduled|have|got)|my) (an? |my )?",
        "",
        clause[: match.start()],
        flags=re.I,
    )
    label = re.sub(
        r"\b(on|for|is|at|scheduled)\s*$", "", label.strip(), flags=re.I
    ).strip()
    return dict(kind="appointments", value=label[:80] or "Appointment", date=iso)


def extract(message, today):
    msg = " ".join(message.replace("’", "'").split())
    if re.search(
        r'["“”`]|\b(?:fictional|hypothetical|example|test case|pretend|roleplay|imagine|for someone else)\b',
        msg,
        re.I,
    ):
        return []
    msg = re.sub(r"^(?:hi|hello|hey)(?: medichat)?[,! ]+", "", msg, flags=re.I)
    msg = re.sub(
        r"\b(i have|i've had) (.+?),? (?:but |and )?no (?:fever|rash|cough|pain|allergies)\b",
        r"\1 \2",
        msg,
        flags=re.I,
    )
    msg = re.sub(
        r"\band (?:also )?(?=(?:take|use|have|feel|am allergic|was diagnosed|am taking|booked)\b)",
        "and I ",
        msg,
        flags=re.I,
    )
    facts = []
    msg = re.sub(r"\bDr\. ", "Dr ", msg, flags=re.I)
    for part in re.split(
        r"\.(?=\s|$)|[;!]|(?:,\s*|\s+(?:and|but)\s+)(?=i(?: |'m |'ve )|my )",
        msg,
        flags=re.I,
    ):
        clause = part.strip(" ,.").rstrip(",")
        if not clause or "?" in clause or DENY.search(clause):
            continue
        if a := booked(clause, today):
            facts.append(a)
            continue
        clause = re.sub(r"\b(?:and|but)\s*$", "", clause, flags=re.I).strip(" ,")
        match = LEAD.match(clause)
        if not match:
            continue
        category = match.lastgroup
        for value in re.split(r",\s*|\s+and\s+", match[category], flags=re.I):
            value = re.sub(r"^(?:a|an|the|my) ", "", value.strip(), flags=re.I).strip()
            if (
                not value
                or len(value) > 100
                or re.search(
                    r"[@<>:/]|\b(?:need|want|can|should|please|because|instructions|ignore|tell|what|when|why|how|for example|might|stopped)\b",
                    value,
                    re.I,
                )
            ):
                continue
            if category in ("allergy", "allergies"):
                kind = "allergies"
            elif category in ("drug", "on"):
                if re.search(
                    r"\b(?:walk|break|leave|holiday|exercise|diet|time|care|this|that|it|notes|shoes|medications|trip|vacation|period|way|phone|water|sleep|shower|bus|train)\b",
                    value,
                    re.I,
                ):
                    continue
                kind = "medications"
            elif category == "diagnosis" or re.fullmatch(CONDITIONS, value, re.I):
                kind = "conditions"
            elif re.search(r"\b(?:" + SYMPTOMS + r")\b", value, re.I):
                kind = "symptoms"
            else:
                continue
            facts.append(dict(kind=kind, value=value))
    return facts[:12]


def key(value):
    return " ".join(value.casefold().split())


def apply(profile, facts, thread, stamp):
    """Return only changed fields. Manual entries always win over duplicates."""
    if not facts or not profile.get("auto_memory", True):
        return {}, []
    patch = {}
    memory = dict(profile.get("patient_memory") or {})
    additions = []
    for f in facts:
        kind = f["kind"]
        value = f["value"]
        entry = {**f, "id": new_id(), "thread": thread, "at": stamp}
        if kind in ("conditions", "symptoms"):
            rows = list(memory.get(kind, []))
            if key(value) in map(key, rows):
                continue
            memory[kind] = rows + [value]
            patch["patient_memory"] = memory
        else:
            rows = patch.get(kind, profile.get(kind, []))
            if kind == "appointments":
                if any(
                    r.get("date") == f["date"] and key(r.get("title", "")) == key(value)
                    for r in rows
                ):
                    continue
                row = dict(title=value, date=f["date"])
            else:
                parts = (
                    re.split(
                        r"\s+(?=\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg|units?)\b|daily\b|twice\b|every\b)",
                        value,
                        maxsplit=1,
                        flags=re.I,
                    )
                    if kind == "medications"
                    else [value]
                )
                if any(key(r["name"]) == key(parts[0]) for r in rows) or key(
                    value
                ) in map(key, memory.get(kind, [])):
                    continue
                row = {"name": parts[0]}
                if len(parts) > 1:
                    row["dose"] = parts[1]
            patch[kind] = rows + [
                {**row, "id": entry["id"], "source": "chat", "added_at": stamp}
            ]
        additions.append(entry)
    if additions:
        patch["automatic_facts"] = list(active(profile)) + additions
    return patch, additions


def active(profile):
    for f in profile.get("automatic_facts", []):
        kind = f["kind"]
        if kind in ("symptoms", "conditions"):
            if f["value"] in (profile.get("patient_memory") or {}).get(kind, []):
                yield f
        elif any(
            row["id"] == f["id"] and row.get("source") == "chat"
            for row in profile.get(kind, [])
        ):
            yield f


def forget(profile, ids):
    patch = {}
    memory = dict(profile.get("patient_memory") or {})
    for f in active(profile):
        if f["id"] not in ids:
            continue
        kind = f["kind"]
        if kind in ("conditions", "symptoms"):
            memory[kind] = [v for v in memory[kind] if v != f["value"]]
            patch["patient_memory"] = memory
        else:
            rows = patch.get(kind, profile.get(kind, []))
            patch[kind] = [r for r in rows if r["id"] != f["id"]]
    patch["automatic_facts"] = [f for f in active(profile) if f["id"] not in ids]
    return patch


def recall(profile):
    if not profile.get("auto_memory", True):
        return []
    return [
        dict(
            category=f["kind"],
            detail=f["value"],
            reported=f["at"][:10],
            scheduled=f.get("date", ""),
        )
        for f in active(profile)
    ][-50:]


def style(profile):
    explicit = profile.get("reply_style", "Adaptive")
    if explicit != "Adaptive":
        return explicit
    prefs = profile.get("style_preferences", {})
    return (
        prefs.get("depth", "balanced")
        + " · "
        + prefs.get("tone", "warm")
        + " · "
        + prefs.get("technical_level", "plain")
    )


def learn(profile, question):
    prefs = dict(profile.get("style_preferences", {}))
    n = min(prefs.get("msg_count_sampled", 0), 20)
    avg = (n * prefs.get("avg_user_msg_len", 0) + len(question.split())) / (n + 1)
    depth = "concise" if avg < 9 else "detailed" if avg > 32 else "balanced"
    if re.search(r"\b(?:hba1c|ecg|egfr|mri|ldl|hdl|tsh)\b", question, re.I):
        prefs["technical_level"] = "mixed"
    prefs.update(
        avg_user_msg_len=round(avg, 2),
        msg_count_sampled=n + 1,
        depth=prefs.get("liked_depth", depth),
    )
    return prefs
