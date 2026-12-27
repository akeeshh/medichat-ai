import base64
import json
from datetime import timedelta

import pandas as pd
import streamlit as st

import clients
import prompts
import safety
import triage
from database import Notice, new_id
from documents import inspect_file, record
from triage import ASSESSMENT_STAGES, EMERGENCY_MESSAGE, emergency
from ui import S, drug_notice, exports, go, heading, now, svg_icon, text, urgency

METRICS = {
    "sleep_hours": (
        "Sleep",
        "h",
        24.0,
        0.25,
        "#605db1",
        "M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z",
    ),
    "water_glasses": (
        "Water",
        "glasses",
        100,
        1,
        "#2d7fbd",
        "M12 2C10 6 5 11 5 15a7 7 0 0 0 14 0C19 11 14 6 12 2Z",
    ),
    "steps": (
        "Steps",
        "steps",
        200000,
        100,
        "#068472",
        "M13 6a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM5 12l3-3 4-1 3 4 4 1M12 9l-2 6 5 3v4M10 15l-3 6H3",
    ),
    "heart_rate_resting": (
        "Resting pulse",
        "bpm",
        300,
        1,
        "#cc5964",
        "M12 21 3 12C-2 5 7 0 12 7 17 0 26 5 21 12ZM3 12H8L10 9 13 15 15 12H21",
    ),
}
LISTS = {
    "medications": (
        "Medication",
        {
            "name": "Name",
            "dose": "Dose as prescribed",
            "frequency": "Frequency",
            "time_of_day": "Time of day",
            "notes": "Notes",
        },
    ),
    "allergies": (
        "Allergy",
        {
            "name": "Allergen",
            "reaction": "Reaction",
            "severity": "Severity",
            "notes": "Notes",
        },
    ),
    "family_history": (
        "Family history",
        {
            "condition": "Condition",
            "relationship": "Relationship",
            "age_at_diagnosis": "Age at diagnosis",
            "notes": "Notes",
        },
    ),
    "surgical_history": (
        "Procedure",
        {
            "procedure": "Procedure",
            "year": "Year",
            "hospital": "Hospital",
            "notes": "Notes",
        },
    ),
}


def snapshot(profile):
    day = profile.get("daily_metrics", {}).get(now().date().isoformat(), {})
    cards = ""
    for field, (label, unit, _, _, color, path) in METRICS.items():
        v = day.get(field)
        value = f"{v:,}" if isinstance(v, (int, float)) else "—"
        icon = svg_icon(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>'
        )
        cards += f'<div class="metric"><small>{icon}{label}</small><div><strong>{value}</strong> <span>{unit}</span></div></div>'
    st.html('<div class="metrics">' + cards + "</div>")
    for delta in changes(profile, now().date()):
        st.warning(delta)
    if day.get("mood"):
        text("Mood · " + day["mood"])


def overview(store):
    heading("Health overview", "Log what you measured. Leave unknown values blank.")
    snapshot(store.profile)
    today = now().date()
    date = st.date_input("Log date", today, max_value=today).isoformat()
    all_days = store.profile.get("daily_metrics", {})
    day = all_days.get(date, {})
    data = {}
    with st.form("metrics" + date):
        for col, (field, (label, unit, limit, step, *_)) in zip(
            st.columns(2) * 2, METRICS.items()
        ):
            value = day.get(field)
            data[field] = col.number_input(
                f"{label} ({unit})",
                type(limit)(0),
                limit,
                value=type(limit)(value) if value is not None else None,
                step=step,
                key=date + field,
            )
        moods = list(
            dict.fromkeys(
                [
                    None,
                    "Great",
                    "Good",
                    "Okay",
                    "Low",
                    "Anxious",
                    "Stressed",
                    day.get("mood"),
                ]
            )
        )
        data["mood"] = st.selectbox(
            "Mood",
            moods,
            index=moods.index(day.get("mood")),
            format_func=lambda m: m or "Not recorded",
            key=date + "mood",
        )
        if st.form_submit_button("Save check-in", type="primary"):
            if all(v is None for v in data.values()):
                raise Notice("Enter at least one measurement or a mood.")
            store.update(
                lambda p: {"daily_metrics": {**p.get("daily_metrics", {}), date: data}}
            )
            go("overview", flash="Check-in saved.")
    if day and st.button("Remove this check-in"):
        store.update(
            lambda p: {
                "daily_metrics": {
                    d: v for d, v in p.get("daily_metrics", {}).items() if d != date
                }
            }
        )
        st.rerun()
    if st.button("View trends", icon=":material/monitoring:"):
        go("insights")


def insights(store):
    heading(
        "Health trends",
        "Compare your own measurements. Missing days are excluded from averages.",
    )
    days = (
        st.radio(
            "Time range",
            [7, 14, 30],
            format_func=lambda d: f"{d} days",
            horizontal=True,
        )
        or 7
    )
    today = now().date()
    log = store.profile.get("daily_metrics", {})
    dates = [(today - timedelta(days=i)).isoformat() for i in reversed(range(days))]
    rows = {d: log[d] for d in dates if d in log}
    reminders = insight_notes(store.profile, today)
    if reminders:
        with st.container(border=True):
            st.subheader("Things to follow up")
            for note in reminders:
                text(note)
            if st.button("Add visit questions"):
                go("visit")
    if not rows:
        st.info("No measurements for this period yet.")
    else:
        st.subheader(f"{len(rows)} of {days} days logged")
        for field, (label, unit, _, _, color, _) in METRICS.items():
            points = [
                (d, r[field])
                for d, r in rows.items()
                if isinstance(r.get(field), (int, float))
            ]
            if not points:
                continue
            avg = sum(x for d, x in points) / len(points)
            with st.container(border=True):
                st.markdown(f"**{label}** · {avg:,.1f} {unit} on average")
                if len(points) > 1:
                    delta = points[-1][1] - points[-2][1]
                    st.caption(
                        f"{delta:+,.2f} {unit} between {points[-2][0]} and {points[-1][0]}"
                    )
                    df = pd.DataFrame(
                        {label: [log.get(d, {}).get(field) for d in dates]},
                        index=pd.to_datetime(dates),
                    )
                    st.line_chart(df, height=160, color=color)
        st.dataframe(
            pd.DataFrame.from_dict(rows, orient="index").rename(
                columns={k: v[0] for k, v in METRICS.items()}
            ),
            use_container_width=True,
        )
        if clients.providers() and st.button("Ask AI about these measurements"):
            text(
                clients.ask(
                    json.dumps(rows)
                    + "\nDescribe measured trends, limitations and questions to bring to a clinician.",
                    S.language,
                )["content"]
            )
    if st.button("Log vitals", type="primary"):
        go("overview")


def describe(row, fields):
    return " · ".join(
        f"{label} — {row[k]}" for k, label in fields.items() if row.get(k)
    )


def medications(store):
    heading("Health history", "Keep an up-to-date list for your next visit.")
    key = st.selectbox("Category", list(LISTS), format_func=lambda k: LISTS[k][0])
    label, fields = LISTS[key]
    rows = store.profile.get(key, [])
    for row in rows:
        with st.container(border=True):
            text(describe(row, fields))
            a, b = st.columns(2)
            if a.button("Edit", key="edit" + row["id"]):
                S["editing" + key] = row["id"]
            with b.popover("Remove"):
                if st.button("Confirm removal", key="del" + row["id"]):
                    store.edit(key, row["id"])
                    st.rerun()
    item = next((r for r in rows if r["id"] == S.get("editing" + key)), {})
    with st.form("form" + key + item.get("id", ""), clear_on_submit=True):
        st.subheader(("Edit " if item else "Add ") + label.lower())
        entry = {
            k: st.text_input(v, value=str(item.get(k, "")), max_chars=240).strip()
            for k, v in fields.items()
        }
        if st.form_submit_button("Save", type="primary"):
            if not entry[next(iter(fields))]:
                raise Notice("Fill in the first field to save.")
            store.edit(
                key, item.get("id") or new_id(), {**item, **entry, "source": "manual"}
            )
            S.pop("editing" + key, None)
            st.rerun()
    if item and st.button("Cancel edit"):
        S.pop("editing" + key, None)
        st.rerun()
    if key == "medications":
        drug_notice(safety.warnings(" ".join(r["name"] for r in rows), store.profile))
    with st.expander("Download medical record"):
        sections = [
            (name, describe(r, f), None)
            for k, (name, f) in LISTS.items()
            for r in store.profile.get(k, [])
        ]
        for kind in ("conditions", "symptoms", "medications"):
            if values := store.profile.get("patient_memory", {}).get(kind, []):
                sections.append(("Reported " + kind, ", ".join(values), None))
        for r in store.entries("records"):
            sections.append((r["name"], r.get("summary", ""), None))
        for r in store.profile.get("appointments", []):
            sections.append((r["title"], r.get("date", ""), None))
        for d, v in sorted(store.profile.get("daily_metrics", {}).items())[-7:]:
            sections.append(
                (
                    d,
                    describe(
                        v, {**{k: m[0] for k, m in METRICS.items()}, "mood": "Mood"}
                    ),
                    None,
                )
            )
        exports(
            "Medical record",
            [("Name", store.profile.get("name") or "Guest", None)] + sections,
            "medical",
        )


def assessment(store):
    heading(
        "Symptom check",
        "Prepare a summary for a clinician. This checklist cannot diagnose or rule out an emergency.",
    )
    stages = [ASSESSMENT_STAGES[7]] + [
        s for s in ASSESSMENT_STAGES if s["key"] != "red_flags"
    ]
    answers = S.setdefault("answers", {})
    idx = S.get("step", 0)
    if st.button("Start over", icon=":material/restart_alt:"):
        go("assessment", answers={}, step=0, report="", danger=False)
    current = {s["key"]: answers[s["key"]] for s in stages[:idx] if s["key"] in answers}
    rating = triage.assessment_score(current)
    if S.get("danger") or (rating and rating["tier"] == 1):
        urgency(triage.score(1, "A possible emergency warning sign was reported."))
        return
    if rating and (idx == len(stages) or rating["tier"] <= 2):
        urgency(rating)
    st.progress(idx / len(stages), text=f"{idx} of {len(stages)} completed")
    if idx < len(stages):
        stage = stages[idx]
        key = stage["key"]
        options = [v for v in stage["options"] if not v.startswith("Other")]
        old = answers.get(key)
        with st.form("stage" + key):
            choice = st.radio(
                stage["question"],
                options,
                index=options.index(old) if old in options else None,
            )
            custom = st.text_input(
                "Or describe in your own words",
                value=old if old and old not in options else "",
                max_chars=500,
            )
            proceed = st.form_submit_button("Continue", type="primary")
        if proceed:
            answer = custom.strip() or choice
            if not answer:
                raise Notice("Choose an option or describe your answer.")
            danger = (
                key == "red_flags"
                and (answer != "No red flags" or choice not in (None, "No red flags"))
            ) or emergency(answer, " ".join(current.values()))
            answers[key] = answer
            go("assessment", step=idx + 1, danger=danger, report="")
    else:
        sections = [
            (stage["key"].replace("_", " ").title(), answers[stage["key"]], None)
            for stage in stages
        ]
        if rating:
            sections.insert(0, ("Urgency estimate", triage.describe(rating), None))
        for label, answer, _ in sections:
            if label != "Urgency estimate":
                text(label + " · " + answer)
        if clients.providers() and st.button("Send answers for an AI visit summary"):
            S.report = clients.ask(json.dumps(answers), S.language, task=prompts.VISIT)[
                "content"
            ]
        if S.get("report"):
            text(S.report)
            sections.append(("AI draft", S.report, None))
        exports("Doctor visit", sections, "assessment")
        if st.button("Prepare for a visit", icon=":material/assignment:"):
            go("visit")
    if idx and st.button("Back"):
        go("assessment", step=idx - 1)


def records(store, rx=False):
    heading(
        "Prescription reader" if rx else "Health records",
        "Check every transcription with a pharmacist before using it."
        if rx
        else "Save a report or an image and search your notes.",
    )
    with st.expander("Upload prescription" if rx else "Add a record", expanded=True):
        file = st.file_uploader(
            "Choose a clear image" if rx else "PDF or image",
            type=["png", "jpg", "jpeg", "webp"] + ([] if rx else ["pdf"]),
            key=("rx" if rx else "report") + S.get("upload_id", ""),
        )
        if file:
            data = file.getvalue()
            extracted, image = inspect_file(file.name, data, rx)
            if image:
                st.image(image, width=245)
            elif not extracted:
                st.warning("No readable text. Try uploading an image of the page.")
            else:
                text(extracted[:400])
            if len(data) > 600000:
                st.warning(
                    "Only notes and extracted text will be saved for files above 600 KB."
                )
            if clients.providers() and (image or extracted):
                if st.button(
                    "Send for transcription" if rx else "Explain with AI",
                    type="primary",
                ):
                    reply = clients.ask(
                        "Transcribe this prescription."
                        if rx
                        else "Explain this record in plain language.\n" + extracted,
                        S.language,
                        image,
                        task=prompts.RX if rx else "",
                    )
                    S["notes" + file.file_id] = reply["content"]
            elif rx:
                st.info(
                    "AI transcription requires a provider. You can still save a copy and notes."
                )
            notes = st.text_area(
                "Review or add notes",
                key="notes" + file.file_id,
                height=155,
                max_chars=10000,
            )
            if notes and rx:
                known = safety.match_prescription(notes)
                if known:
                    st.caption(
                        "Names also in the reference list · "
                        + ", ".join(known)
                        + ". A match cannot confirm a transcription."
                    )
                drug_notice(safety.warnings(notes, store.profile))
            if st.button("Save to records", icon=":material/save:"):
                if len(data) > 600000 and not (notes.strip() or extracted):
                    raise Notice("Add notes or choose a smaller file.")
                entry = record(
                    file.name,
                    data,
                    extracted,
                    notes,
                    now().isoformat(),
                    "prescription" if rx else "report",
                )
                store.write("records", entry["id"], entry)
                go("records", upload_id=new_id(), flash="Record saved.")
    if rx:
        return
    query = st.text_input("Search records", placeholder="File name or notes").casefold()
    matches = [
        r
        for r in store.entries("records")
        if query in (r["name"] + " " + r.get("summary", "")).casefold()
    ]
    if not matches:
        st.caption("No matching records." if query else "No records yet.")
    for row in matches:
        k = row["id"]
        with st.container(border=True):
            text(row["name"])
            st.caption(
                row.get("uploaded_at", "")[:10]
                + " · "
                + (row.get("record_type") or "Record")
            )
            if st.checkbox("View details", key="view" + k):
                item = store.read("records", k)
                text(item.get("summary") or "No notes")
                if item.get("raw_text"):
                    with st.expander("Extracted text"):
                        text(item["raw_text"])
                if item.get("file_data_b64"):
                    raw = base64.b64decode(item["file_data_b64"])
                    if (
                        item["name"]
                        .lower()
                        .endswith((".jpg", ".png", ".webp", ".jpeg"))
                    ):
                        st.image(raw, width=245)
                    st.download_button(
                        "Download original", raw, item["name"], key="download" + k
                    )
                else:
                    st.caption("Original file not retained.")
                with st.popover("Remove record"):
                    if st.button("Confirm deletion", key="delete" + k):
                        store.delete("records", k)
                        st.rerun()


def library(store):
    heading(
        "Health library",
        "Look up a general topic using current public health information.",
    )
    if "OpenAI" in clients.providers():
        with st.form("library"):
            topic = st.text_input(
                "Health topic",
                placeholder="For example, keeping a sleep diary",
                max_chars=160,
            )
            st.caption(
                "This sends only the topic to OpenAI web search. Leave out names, personal details and records."
            )
            lookup = st.form_submit_button(
                "Find sources", type="primary", icon=":material/search:"
            )
        if lookup:
            S.pop("reference", None)
            if not topic.strip():
                raise Notice("Enter a topic.")
            if emergency(topic):
                st.error(EMERGENCY_MESSAGE)
            with st.spinner("Checking public health sources…"):
                S.reference = (topic, *clients.reference_search(topic))
        if S.get("reference"):
            title, summary, sources = S.reference
            with st.container(border=True):
                text(title)
                text(summary.replace("**", ""))
                st.caption("AI summary · Check the linked guidance for context.")
                for link, label in sources.items():
                    st.link_button(label or link, link, icon=":material/open_in_new:")
    st.subheader("Browse trusted resources")
    for label, url in [
        ("Healthdirect Australia", "https://www.healthdirect.gov.au/"),
        ("Pregnancy, Birth and Baby", "https://www.pregnancybirthbaby.org.au/"),
        ("NHS health information", "https://www.nhs.uk/health-a-to-z/"),
        ("MedlinePlus", "https://medlineplus.gov/"),
    ]:
        st.link_button(label, url, icon=":material/open_in_new:")


def changes(profile, today):
    days = profile.get("daily_metrics", {})
    current = days.get(today.isoformat(), {})
    previous = days.get((today - timedelta(days=1)).isoformat(), {})
    out = []
    for key, threshold in (
        ("heart_rate_resting", 20),
        ("sleep_hours", 2),
        ("steps", 5000),
        ("water_glasses", 4),
    ):
        a, b = previous.get(key), current.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if a - b >= threshold or (
                key == "heart_rate_resting" and b - a >= threshold
            ):
                label, unit = METRICS[key][:2]
                out.append(
                    f"{label} · {b - a:+g} {unit} compared with yesterday’s log. Check both entries."
                )
    pulse = current.get("heart_rate_resting")
    if isinstance(pulse, (int, float)) and (pulse > 100 or pulse < 60):
        out.append(
            "Resting pulse is outside the typical adult reference range of 60–100 bpm. Age, fitness and medicines can affect it. Discuss unexpected readings with a clinician."
        )
    return out


def insight_notes(profile, today):
    notes = changes(profile, today)
    if profile.get("family_history"):
        notes.append("Ask your GP how your recorded family history affects screening.")
    meds = profile.get("medications", [])
    if any(not m.get("dose") or not m.get("frequency") for m in meds):
        notes.append("Check missing medication doses or schedules with a pharmacist.")
    if profile.get("appointments") and not any(
        a["date"][:10] >= today.isoformat() for a in profile["appointments"]
    ):
        notes.append(
            "No upcoming visit is recorded. Check whether a follow-up was requested."
        )
    if profile.get("daily_metrics"):
        count = sum(
            (today - timedelta(days=i)).isoformat() in profile["daily_metrics"]
            for i in range(7)
        )
        if count < 4:
            notes.append(
                f"Measurements recorded on {count} of the last 7 days. More entries would help show a pattern."
            )
    return notes
