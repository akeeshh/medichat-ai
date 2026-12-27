"""Patient-controlled, local visit preparation. No requests to AI services."""

from datetime import timedelta

import streamlit as st

from health import LISTS, METRICS, describe
from ui import S, exports, heading, now, text


def timeline(store):
    """Dated reports only, ordered by when reported, not inferred onset."""
    import re

    from memory import SYMPTOMS

    rows = []
    for chat in store.entries("conversations")[:20]:
        item = store.read("conversations", chat["id"])
        for msg in item.get("messages", []):
            if msg.get("role") != "user":
                continue
            body = msg.get("content", "")
            if re.search(r"\b(?:" + SYMPTOMS + r")\b", body, re.I):
                stamp = msg.get("at") or str(item.get("last_updated", ""))[:10]
                rows.append(str(stamp)[:10] + " · " + body[:350])
    return sorted(rows, reverse=True)[:15]


def sections(profile, today):
    data = {}
    memory = profile.get("patient_memory", {})
    for k in ("conditions", "symptoms"):
        data[k.title()] = list(memory.get(k, []))
    for k, (label, fields) in LISTS.items():
        data[label] = [describe(r, fields) for r in profile.get(k, [])]
    data["Medication"] += memory.get("medications", [])
    labels = {k: v[0] + " (" + v[1] + ")" for k, v in METRICS.items()}
    labels["mood"] = "Mood"
    data["Last 7 days"] = [
        d
        + " · "
        + " · ".join(
            f"{label} {v[k]}" for k, label in labels.items() if v.get(k) is not None
        )
        for d, v in sorted(profile.get("daily_metrics", {}).items())
        if (today - timedelta(days=6)).isoformat() <= d <= today.isoformat()
    ]
    return {k: rows for k, rows in data.items() if rows}


def page(store):
    heading(
        "Visit planner",
        "Prepare a one-visit handout. Only checked sections go into the download. Nothing is sent to AI.",
    )
    today = now().date()
    appointments = sorted(
        (
            r
            for r in store.profile.get("appointments", [])
            if r["date"][:10] >= today.isoformat()
        ),
        key=lambda a: a["date"],
    )
    selected = st.selectbox(
        "Appointment",
        [None, *appointments],
        format_func=lambda a: (
            a["date"].replace("T", " ") + " · " + a["title"] if a else "General visit"
        ),
    )
    key = selected["id"] if selected else "general"
    saved = store.profile.get("visit_plans", {}).get(key, {})
    main = st.text_area(
        "Main concern and when it began",
        saved.get("concern", ""),
        max_chars=1500,
        key="reason" + key,
    )
    questions = st.text_area(
        "Questions for my clinician",
        saved.get("questions", (selected or {}).get("notes", "")),
        max_chars=1500,
        key="questions" + key,
    )
    if st.button("Save my questions", icon=":material/bookmark:"):
        store.update(
            lambda p: {
                "visit_plans": {
                    **p.get("visit_plans", {}),
                    key: dict(concern=main, questions=questions),
                }
            }
        )
        st.success(
            "Saved to your profile." if store.uid else "Saved for this guest session."
        )
    items = []
    if selected:
        items.append(
            ("Appointment", selected["date"] + " · " + selected["title"], None)
        )
    if main.strip():
        items.append(("Main concern", main, None))
    if questions.strip():
        items.append(("Questions", questions, None))
    st.subheader("Choose what to include")
    data = sections(store.profile, today)
    if st.checkbox("Load symptom timeline from my last 20 chats"):
        data["Symptom mentions"] = timeline(store)
        st.caption(
            "Dates reflect the report or conversation date. Check these excerpts for accuracy."
        )
    if S.get("answers"):
        data["Symptom check"] = [
            k.replace("_", " ").title() + " · " + v for k, v in S.answers.items()
        ]
    for label, rows in data.items():
        if rows and st.checkbox(label, key="include" + label):
            edited = st.text_area(
                "Review " + label.lower(),
                "\n".join(rows),
                height=120,
                key="editplan" + label + key,
            )
            if edited.strip():
                items.append((label, edited, None))
    if not items:
        st.info("Add a concern or select a section to preview your handout.")
        return
    with st.container(border=True):
        st.subheader("Visit handout")
        st.caption(
            "Patient-reported information. Check medicine names, doses and allergies before sharing. Omitted items are unknown."
        )
        for label, value, _ in items:
            st.markdown("**" + label + "**")
            text(value)
        exports(
            "Visit plan",
            [
                (
                    "Patient notes",
                    "Self-reported. Confirm medicines and allergies. Missing information is unknown.",
                    None,
                ),
                *items,
            ],
            "plan",
        )
