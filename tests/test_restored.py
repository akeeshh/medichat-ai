import json
from datetime import date, datetime, timedelta, timezone

import pytest
from streamlit.testing.v1 import AppTest

import appointments
import bubbles
import clients
import database
import health
import memory
import planner
import safety
import triage

DAY = date(2026, 12, 27)
SAMPLE = "I have asthma and take metformin 500 mg twice daily. I’m allergic to penicillin. I've had a cough for 3 days. I booked a GP appointment tomorrow at 3 pm."


def test_all_memory_categories():
    facts = memory.extract(SAMPLE, DAY)
    profile, saved = memory.apply({}, facts, "thread", DAY.isoformat())
    assert set(f["kind"] for f in saved) == set(memory.KEYS)
    assert profile["appointments"][0]["date"] == "2026-12-28T15:00"
    assert profile["medications"][0]["name"] == "metformin"
    assert profile["medications"][0]["dose"] == "500 mg twice daily"
    assert profile["patient_memory"]["conditions"] == ["asthma"]
    assert len(memory.recall(profile)) == 5
    assert memory.apply(profile, facts, "thread", DAY.isoformat()) == ({}, [])
    profile.update(memory.forget(profile, [f["id"] for f in saved]))
    assert not memory.recall(profile)
    assert not profile["medications"] and not profile["allergies"]


@pytest.mark.parametrize(
    "statement",
    [
        "My mother has diabetes.",
        "I'm not allergic to peanuts.",
        "I don't take aspirin.",
        "I stopped taking metformin.",
        "I think I have asthma.",
        "If I have asthma, what happens?",
        "I used to take warfarin.",
        "I am on holiday.",
        "I have a friend with headaches.",
        "I should book a GP appointment tomorrow.",
        "What if I take warfarin?",
        "I take care of my dad.",
        "I have no symptoms.",
        "I have a GP appointment on 2027-02-30.",
        "This fictional patient said I have asthma.",
        "I have asthma?",
        "I was prescribed penicillin but stopped it.",
        "I have a family history of diabetes.",
        "Can I take aspirin for a headache?",
    ],
)
def test_no_auto_fact(statement):
    assert not memory.extract(statement, DAY)


@pytest.mark.parametrize(
    "report,tier",
    [
        ("MediChat, I have chest pressure and nausea", 1),
        ("I can't breathe", 1),
        ("No fever but I have chest pain", 1),
        ("High fever and chills", 2),
        ("My knee pain is 9/10", 2),
        ("I've had a persistent cough", 3),
        ("I have a headache", 4),
        ("No chest pain, I have a mild cough and it is getting better", 5),
        ("I have no fever", None),
        ("Thanks!", None),
        ("What is asthma?", None),
        ("No chest pain, but severe dizziness", 2),
    ],
)
def test_tiers(report, tier):
    result = triage.assess_triage_tier(report)
    assert (result and result["tier"]) == tier


def test_guided_levels():
    check = {
        "red_flags": "No red flags",
        "main_symptom": "Cough",
        "severity": "1-2 (Mild)",
        "pattern": "Getting better",
    }
    assert triage.assessment_score(check)["tier"] == 5
    check["severity"] = "7-8 (Severe)"
    assert triage.assessment_score(check)["tier"] == 2
    check["red_flags"] = "Fainting or confusion"
    assert triage.assessment_score(check)["tier"] == 1


def test_confirmed_not_changed():
    profile = {
        "medications": [{"id": "manual", "name": "Metformin", "dose": "existing"}]
    }
    patch, added = memory.apply(profile, memory.extract(SAMPLE, DAY), "t", "2026-12-27")
    assert "medications" not in patch
    assert not memory.recall({**patch, "auto_memory": False})
    assert not memory.apply(
        {"auto_memory": False}, memory.extract(SAMPLE, DAY), "t", ""
    )[1]


def test_review_replaces_disputed_draft(monkeypatch):
    monkeypatch.setattr(clients, "providers", lambda: ["OpenAI", "Anthropic"])
    monkeypatch.setattr(
        clients,
        "complete",
        lambda name, *a: (
            "draft"
            if name == "OpenAI"
            else json.dumps(
                dict(verdict="correct", reason="Changed", answer="corrected")
            )
        ),
    )
    response = clients.ask("question", review=True)
    assert response["content"] == "corrected"
    assert response["verdict"] == "correct"
    assert "Claude" in response["verify_text"]
    assert "draft" not in json.dumps(response)


def test_flags_and_dates():
    p = {"medications": [{"name": "Warfarin"}], "allergies": [{"name": "penicillin"}]}
    assert safety.warnings("ibuprofen", p)
    assert safety.warnings("penicillin", p)
    assert not safety.warnings("Water and sleep", p)
    assert safety.match_prescription("Aspirin") == ["aspirin"]
    p["daily_metrics"] = {
        "2026-12-26": {"sleep_hours": 8, "steps": 8000},
        "2026-12-27": {"sleep_hours": 5, "steps": 0},
    }
    assert len(health.changes(p, DAY)) == 2
    assert "steps) 0" in planner.sections(p, DAY)["Last 7 days"][-1]
    assert "<img" not in bubbles.paragraphs("<img src='https://invalid.example'>")


def test_feed_refresh():
    t = datetime.now(timezone.utc)
    config = dict(
        ics_url="https://calendar.google.com/test", last_sync_at=t.isoformat()
    )
    assert not appointments.due(config, t)
    assert appointments.due(config, t + timedelta(hours=2))
    assert not appointments.due({**config, "auto_sync": False}, t + timedelta(hours=2))


def test_chat_recall_undo_feedback_and_export(monkeypatch):
    monkeypatch.setattr(database, "connection", lambda: None)
    monkeypatch.setattr(clients, "providers", lambda: ["OpenAI"])
    requests = []

    def complete(name, system, query, image):
        requests.append(json.loads(query))
        return "Sample answer"

    monkeypatch.setattr(clients, "complete", complete)
    app = AppTest.from_file("app.py", default_timeout=12).run()

    def send(msg):
        next(x for x in app.text_input if x.label == "Health question").set_value(msg)
        next(b for b in app.button if b.help == "Send").click().run()
        assert not app.error and not app.exception

    send(SAMPLE)
    profile = app.session_state["guest"]["profile"]
    assert len(memory.recall(profile)) == 5
    next(b for b in app.button if b.label == "Helpful").click().run()
    assert profile["style_preferences"]["thumbs_up"] == 1
    app.button(key="nav_chat").click().run()
    send("What allergies did I mention?")
    assert any(
        f["detail"] == "penicillin"
        for f in requests[-1]["previously_reported_unverified"]
    )
    app.toggle(key="memory_chat").set_value(False).run()
    send("I have hypertension.")
    assert "previously_reported_unverified" not in requests[-1]
    assert len(profile["automatic_facts"]) == 5
    app.button(key="nav_settings").click().run()
    next(b for b in app.button if b.label == "Forget").click().run()
    assert len(profile["automatic_facts"]) == 4
    for key in [
        "nav_visit",
        "nav_eval",
        "nav_medications",
        "nav_insights",
        "nav_appointments",
    ]:
        app.button(key=key).click().run()
        assert not app.error and not app.exception


def test_history_is_relevant_and_patient_only():
    import chat

    store = database.Store({})
    store.write(
        "conversations",
        "a",
        {
            "first_user_msg": "I have a cough",
            "messages": [
                {"role": "user", "content": "What about my migraines?"},
                {"role": "assistant", "content": "migraines answer"},
            ],
        },
    )
    assert json.loads(chat.context(store, "What should I do about migraines?"))[
        "past_questions"
    ] == ["What about my migraines?"]
    assert not json.loads(chat.context(store, "What should I bring?"))["past_questions"]


def test_deletion_drops_auto_copy():
    store = database.Store({})
    patch, added = memory.apply(
        {}, memory.extract("I take aspirin.", DAY), "x", DAY.isoformat()
    )
    store.patch(**patch)
    store.edit("medications", added[0]["id"])
    assert store.profile["automatic_facts"] == []


def test_invalid_review_never_displays_raw_output():
    result = clients.reviewed({"content": "initial"}, "untrusted raw output", "Claude")
    assert result["verdict"] == "unstructured"
    assert "untrusted" not in result["verify_text"]


def test_escalation_keeps_reviewed_instructions(monkeypatch):
    rendered = []
    monkeypatch.setattr(bubbles.st, "html", rendered.append)
    msg = clients.reviewed(
        {"content": "old draft"},
        json.dumps(
            {
                "answer": "Revised instructions",
                "reason": "missed warning",
                "verdict": "escalate",
            }
        ),
        "Claude",
    )
    bubbles.render(dict(msg, urgent=True, urgency=triage.score(1, "red flag")))
    assert (
        "Revised instructions" in rendered[0]
        and "old draft" not in rendered[0]
        and "Urgency 1" in rendered[0]
    )
