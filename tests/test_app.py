import hashlib
import io
from zoneinfo import ZoneInfo

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import appointments
import clients
import database
import documents
import triage


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(database, "connection", lambda: None)
    monkeypatch.setattr(clients, "providers", lambda: [])


@pytest.mark.parametrize(
    "phrase",
    [
        "I can’t breathe",
        "MediChat, I have chest pain",
        "slurred speech",
        "I am choking",
        "severe bleeding",
        "throat closing",
        "I had a seizure",
        "one-sided weakness",
        "trouble breathing",
        "I have chest tightness, nausea and sweating",
    ],
)
def test_danger(phrase):
    assert triage.emergency(phrase)


def test_history_and_boundaries():
    assert not triage.emergency("I like the backstroke")
    assert triage.emergency("now I feel nausea", "chest tight and sweating")


@pytest.mark.parametrize(
    "page",
    [
        "chat",
        "settings",
        "history",
        "records",
        "rx_reader",
        "library",
        "overview",
        "insights",
        "assessment",
        "medications",
        "appointments",
        "partners",
        "privacy",
    ],
)
def test_pages_and_url_isolation(page):
    app = AppTest.from_file("app.py", default_timeout=15)
    app.query_params.update({"mode": page, "s": "obsolete", "del_conv": "any"})
    app.run()
    assert not app.exception and not app.error
    assert app.session_state["page"] == page and not app.session_state["uid"]
    assert not app.query_params


def test_session():
    app = AppTest.from_file("app.py", default_timeout=15).run()
    app.text_input[0].set_value("My shoulder aches")
    next(b for b in app.button if b.help == "Send").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state["guest"]["conversations"]) == 1
    app.button(key="mobile_history").click().run()
    assert app.text_input[0].label == "Search conversations"
    app.button(key="mobile_chat").click().run()
    assert app.session_state["messages"] == []
    assert (
        not AppTest.from_file("app.py")
        .run()
        .session_state["guest"]
        .get("conversations")
    )


def test_image_pdf():
    buf = io.BytesIO()
    Image.new("RGB", (90, 100)).save(buf, "PNG")
    _, pic = documents.inspect_file("test.png", buf.getvalue(), True)
    raw = documents.pdf(
        "Report",
        "2026",
        [("test", "Glucose 5.3 mmol/L", pic), ("history", "word " * 3000, None)],
    )
    assert "5.3 mmol/L" in documents.inspect_file("a.pdf", raw)[0]
    assert not documents.record("test", b"x" * 800000, "", "", "", "")["has_file"]
    for name in ("x.png", "x.pdf"):
        with pytest.raises(database.Notice):
            documents.inspect_file(name, b"bad file")


def test_fallback(monkeypatch):
    monkeypatch.setattr(clients, "providers", lambda: ["one", "two", "three"])

    def fake(name, *args):
        if name == "one":
            raise TimeoutError()
        return name

    monkeypatch.setattr(clients, "complete", fake)
    r = clients.ask("Question", review=True)
    assert r["content"] == "two" and "three" in r["verify_text"]
    monkeypatch.setattr(clients, "providers", lambda: ["one"])
    with pytest.raises(database.Notice):
        clients.ask("question")


def test_calendar():
    raw = b"BEGIN:VCALENDAR\nBEGIN:VEVENT\nUID:test\nDTSTART:20260105T230000Z\nSUMMARY:Clinic\nEND:VEVENT\nEND:VCALENDAR"
    events = appointments.import_events(raw, ZoneInfo("Australia/Melbourne"), True)
    assert events[0]["date"] == "2026-01-06T10:00"
    rows = appointments.merge_events([], events)
    assert appointments.merge_events(rows, events) == rows
    with pytest.raises(database.Notice):
        appointments.fetch("http://example.com")


def test_pin(monkeypatch):
    monkeypatch.setattr(database, "setting", lambda k: "test")
    uid = "a" * 64
    legacy = hashlib.sha256(("7890" + uid + "test").encode()).hexdigest()
    assert database.verify_pin("7890", uid, legacy)
    hashed = database.hash_pin("12345678", uid)
    assert database.verify_pin("12345678", uid, hashed)
    assert not database.verify_pin("98765432", uid, hashed)
    assert not database.verify_pin("", uid, "")


def test_online_journey(monkeypatch):
    monkeypatch.setattr(clients, "providers", lambda: ["OpenAI", "Groq"])
    calls = []

    def answer(name, system, question, image):
        calls.append((name, question))
        return "Test response"

    monkeypatch.setattr(clients, "complete", answer)
    app = AppTest.from_file("app.py").run()
    app.text_input[0].set_value("I am tired")
    next(b for b in app.button if b.help == "Send").click().run()
    assert not app.error and not app.exception and len(calls) == 1
    assert "user_context" not in calls[0][1]
    app.text_input[0].set_value("I can't breathe")
    next(b for b in app.button if b.help == "Send").click().run()
    assert app.session_state["messages"][-1]["urgent"]
    assert len(calls) == 1


def test_missing_ai_no_fake_response():
    with pytest.raises(database.Notice):
        clients.ask("Question")


@pytest.mark.parametrize(
    "phrase",
    [
        "I am pregnant and have a severe headache",
        "My 6-week-old baby has a temperature of 38.5 C",
        "My newborn has a fever",
    ],
)
def test_offline_alerts(phrase):
    assert triage.emergency(phrase)


def test_review_is_opt_in_and_labelled(monkeypatch):
    monkeypatch.setattr(clients, "providers", lambda: ["OpenAI", "Anthropic"])
    monkeypatch.setattr(clients, "setting", lambda key, default: default)
    calls = []

    def fake(name, *args, review_model=None):
        calls.append(name)
        if name == "Anthropic":
            raise TimeoutError()
        return "review" if review_model else "primary"

    monkeypatch.setattr(clients, "complete", fake)
    assert "verify_text" not in clients.ask("question")
    assert calls == ["OpenAI"]
    reviewed = clients.ask("question", review=True)
    assert reviewed["content"] == "primary"
    assert "same provider, separate model" in reviewed["verify_text"]
    assert "review" in reviewed["verify_text"]
