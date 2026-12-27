import base64
import json
import re
from datetime import datetime, timezone

import streamlit as st

import clients
import prompts
import rag
from database import Notice, enabled, new_id
from documents import inspect_file, record
from triage import EMERGENCY_MESSAGE, emergency
from ui import S, exports, go, heading, hero, now, text


def new_chat():
    if S.get("pending_chat"):
        go("chat")
    for k in (
        "thread",
        "draft",
        "voice",
        "chat_file",
        "pending_chat",
        "chat_attachment",
        "visit",
        "resume",
    ):
        S.pop(k, None)
    S.messages = []
    S.compose_id = new_id()
    go("chat")


def open_chat(item):
    if S.get("pending_chat"):
        go("chat")
    S.thread = item["id"]
    S.messages = item["messages"]
    S.compose_id = new_id()
    for key in ("pending_chat", "chat_attachment", "visit", "draft"):
        S.pop(key, None)
    go("chat")


def history(store):
    heading("Conversations", "Search by title or opening question.")
    if st.button("New conversation", icon=":material/add:"):
        new_chat()
    query = st.text_input("Search conversations").strip().casefold()
    items = store.entries("conversations")
    matches = [
        c
        for c in items
        if query in (c.get("title", "") + " " + c.get("first_user_msg", "")).casefold()
    ]
    if not matches:
        st.info("No matches." if items else "Your conversations will appear here.")
    for c in matches:
        k = c["id"]
        with st.container(border=True):
            text(c.get("title") or "Untitled chat")
            st.caption(
                str(c.get("last_updated", ""))[:16]
                + " · "
                + str(c.get("message_count", 0))
                + " messages"
            )
            a, b = st.columns(2)
            if a.button("Continue", key="open" + k, icon=":material/arrow_forward:"):
                open_chat(store.read("conversations", k))
            with b.popover("Delete", icon=":material/delete:"):
                if st.button("Delete permanently", key="remove" + k):
                    store.delete("conversations", k)
                    if S.get("thread") == k:
                        S.messages = []
                        for field in (
                            "thread",
                            "pending_chat",
                            "visit",
                            "chat_attachment",
                        ):
                            S.pop(field, None)
                    st.rerun()


def context(store, question):
    fields = (
        "patient_memory",
        "medications",
        "allergies",
        "family_history",
        "surgical_history",
        "daily_metrics",
        "appointments",
    )
    data = {k: store.profile.get(k, []) for k in fields}
    data["daily_metrics"] = sorted((data["daily_metrics"] or {}).items())[-7:]
    data["record_summaries"] = [
        r.get("summary", "")[:750]
        for r in store.entries("records")[:4]
        if r.get("record_type") != "prescription"
    ]
    words = set(re.findall(r"\w{4,}", question.lower()))
    history = [c for c in store.entries("conversations") if c["id"] != S.get("thread")]
    ranked = sorted(
        history,
        key=lambda c: len(
            words & set(re.findall(r"\w+", str(c.get("first_user_msg", "")).lower()))
        ),
        reverse=True,
    )
    data["past_questions"] = [c.get("first_user_msg", "") for c in ranked[:3]]
    return json.dumps(data, ensure_ascii=False, default=str)[:11000]


def send(store, question, file=None):
    if S.get("pending_chat"):
        raise Notice("Retry saving the last response first.")
    prior = [m.get("content", "") for m in S.messages if m.get("role") == "user"]
    urgent = emergency(question, " ".join(prior[-2:]))
    msg = dict(role="user", content=question, ts=now().strftime("%H:%M"))
    record_data = None
    if urgent:
        st.error(EMERGENCY_MESSAGE)
        reply = dict(
            role="assistant",
            content=EMERGENCY_MESSAGE,
            engine="Emergency warning",
            urgent=True,
        )
    elif not clients.providers():
        reply = dict(
            role="assistant",
            content="Saved as a visit note. AI is offline, so no medical assessment was made. You can keep adding details or use Symptom check to organise them for a clinician.",
            engine="Journal",
        )
    else:
        refs = []
        question_data = {
            "conversation": [
                [m["role"], m.get("content", "")[:2500]] for m in S.messages[-12:]
            ],
            "question": question,
        }
        if S.get("personalise"):
            question_data["user_context"] = context(store, question)
        if S.get("chat_attachment") and not file:
            question_data["previous_document"] = S.chat_attachment
        image = None
        if file:
            raw = file.getvalue()
            extracted, image = inspect_file(file.name, raw)
            if not extracted and not image:
                raise Notice("No readable PDF text. Try a clear image of the page.")
            msg.update(file_name=file.name, type="image" if image else "pdf")
            question_data["document"] = extracted
        if S.get("use_search"):
            refs = rag.search(question)
            question_data["references"] = {
                str(i): ref for i, ref in enumerate(refs or [], 1)
            }
        question_data["preferred_style"] = store.profile.get("reply_style", "Concise")
        reply = clients.ask(
            json.dumps(question_data, ensure_ascii=False),
            S.language,
            image,
            S.get("review", False),
        )
        if S.get("use_search"):
            reply["sources"] = [
                source + " · " + title for source, title, _ in refs or []
            ]
            reply["retrieval"] = (
                "Search unavailable"
                if refs is None
                else "No close matches"
                if not refs
                else "Retrieved context"
            )
        if file:
            record_data = record(
                file.name,
                raw,
                extracted,
                reply["content"],
                now().isoformat(),
                msg["type"],
            )
            msg["record_id"] = record_data["id"]
            if not record_data["has_file"]:
                msg["attachment_note"] = (
                    "Only extracted text or the summary is retained for files over 600 KB."
                )
            S.chat_attachment = extracted or reply["content"]
    reply["ts"] = now().strftime("%H:%M")
    S.messages = S.messages + [msg, reply]
    S.pop("visit", None)
    S.setdefault("thread", new_id())
    S.pending_chat = {"record": record_data}
    S.compose_id = new_id()
    go("chat")


def save_pending(store):
    entry = S.pending_chat.get("record")
    if entry:
        store.write("records", entry["id"], entry)
    title = next(
        (m["content"] for m in S.messages if m["role"] == "user" and m.get("content")),
        "Visit notes",
    )
    item = dict(
        title=" ".join(title.split())[:70],
        messages=S.messages,
        message_count=len(S.messages),
        first_user_msg=title[:240],
        last_assistant_msg=S.messages[-1]["content"][:320],
        last_updated=datetime.now(timezone.utc),
    )
    if (
        store.uid
        and len(json.dumps(item, ensure_ascii=False, default=str).encode()) > 900000
    ):
        raise Notice(
            "Conversation storage limit reached. Export this conversation before starting another."
        )
    store.write("conversations", S.thread, item)
    del S.pending_chat


def conversation(store):
    sections = []
    for i, msg in enumerate(S.messages):
        me = msg.get("role") == "user"
        body = msg.get("content", "")
        picture = None
        with st.chat_message(
            "user" if me else "assistant",
            avatar=":material/person:" if me else ":material/ecg_heart:",
        ):
            if msg.get("file_name"):
                text(msg["file_name"])
                if msg.get("attachment_note"):
                    st.caption(msg["attachment_note"])
            if msg.get("type") == "image":
                try:
                    img = (
                        store.read("records", msg["record_id"])
                        if msg.get("record_id")
                        else msg
                    )
                    encoded = img.get("file_data_b64") or img.get("image_b64")
                    if encoded:
                        picture = base64.b64decode(encoded)
                        st.image(picture, width=240)
                except Notice:
                    st.caption("Attachment unavailable.")
            if msg.get("urgent"):
                st.error(EMERGENCY_MESSAGE)
            else:
                text(body)
            if msg.get("verify_text"):
                st.markdown("**Second opinion**")
                text(msg["verify_text"])
                body += "\nSecond opinion · " + msg["verify_text"]
            if msg.get("retrieval"):
                with st.expander(msg["retrieval"]):
                    for n, source in enumerate(msg.get("sources", []), 1):
                        text(f"{n}. {source}")
            st.caption(" · ".join(filter(None, [msg.get("engine"), msg.get("ts")])))
        sections.append(("You" if me else "MediChat", body, picture))
    if S.get("pending_chat"):
        try:
            save_pending(store)
            st.rerun()
        except Exception:
            st.warning("Not saved. Retry or download your conversation before leaving.")
            if st.button("Discard unsaved exchange"):
                S.messages = S.messages[:-2]
                S.pop("pending_chat", None)
                S.pop("chat_attachment", None)
                st.rerun()
            if st.button("Retry save"):
                st.rerun()
    with st.expander("Visit summary & downloads"):
        exports("Conversation", sections, "conversation")
        if (
            clients.providers()
            and not S.messages[-1].get("urgent")
            and st.button("Prepare visit summary with AI")
        ):
            S.visit = clients.ask(
                str([(x, y) for x, y, _ in sections])[-18000:],
                S.language,
                task=prompts.VISIT,
            )["content"]
        if S.get("visit"):
            text(S.visit)
            exports("Visit summary", [("Draft for review", S.visit, None)], "visit")


def composer(store):
    online = bool(clients.providers())
    identifier = S.compose_id
    file = None
    with st.container(key="composer"), st.form("ask" + identifier, border=False):
        a, b = st.columns([10, 1])
        draft = a.text_input(
            "Health question",
            key="q" + identifier,
            max_chars=4000,
            placeholder="Ask a health question…"
            if online
            else "Add a symptom or note…",
            label_visibility="collapsed",
        )
        clicked = b.form_submit_button(
            "",
            icon=":material/arrow_upward:",
            type="primary",
            help="Send",
            use_container_width=True,
        )
    if online:
        st.caption("Chat and files go to AI providers. Check replies with a clinician.")
        with st.expander("Attach a report, image or voice note"):
            file = st.file_uploader(
                "Files sent in chat are added to Records. Only files up to 600 KB are retained in full.",
                type=["png", "jpg", "jpeg", "pdf", "webp"],
                key="file" + identifier,
            )
            if {"OpenAI", "Groq"}.intersection(clients.providers()):
                audio = st.audio_input("Record a question", key="audio" + identifier)
                if audio and st.button("Transcribe with AI"):
                    S.transcript = clients.transcribe(audio.getvalue())
                    st.rerun()
        with st.expander("Personalisation & second opinion"):
            S.personalise = st.checkbox(
                "Include my health profile, recent record summaries and past questions",
                S.get("personalise", False),
            )
            if (
                len(clients.providers()) > 1 or "OpenAI" in clients.providers()
            ) and enabled("ENABLE_DUAL_REVIEW", True):
                S.review = st.checkbox(
                    "Request a second AI review (another provider or a separate OpenAI model)",
                    S.get("review", False),
                )
            if enabled("ENABLE_RAG"):
                S.use_search = st.checkbox(
                    "Search medical references", S.get("use_search", False)
                )
            styles = ["Concise", "Detailed", "Plain language"]
            current = store.profile.get("reply_style", "Concise")
            style = st.selectbox(
                "Reply style",
                styles,
                index=styles.index(current) if current in styles else 0,
            )
            if style != current:
                store.patch(reply_style=style)
    else:
        st.caption(
            "Journal mode · AI is offline. You can save notes, track your health and prepare for a visit."
        )
    if clicked:
        question = draft.strip() or ("Please explain this file." if file else "")
        if not question:
            st.warning("Enter a question or note first.")
        else:
            with st.spinner("Preparing your reply…" if online else "Saving note…"):
                send(store, question, file)


def home(store):
    from health import snapshot

    if "transcript" in S:
        S["q" + S.compose_id] = S.pop("transcript")
    if S.messages:
        heading("Your conversation")
        conversation(store)
    else:
        hero(store.profile.get("name", ""))
    composer(store)
    if S.messages:
        last = next(
            (m.get("content", "") for m in reversed(S.messages) if m["role"] == "user"),
            "",
        )
        if last and not S.messages[-1].get("urgent"):
            with st.expander("Remember for future conversations"):
                st.caption(
                    "Review the wording before saving to your profile. You can edit this in settings."
                )
                category = st.selectbox(
                    "Save as", ["symptoms", "conditions", "medications"]
                )
                entry = st.text_input(
                    "Confirmed detail",
                    last[:200],
                    key=f"fact{S.compose_id}",
                    max_chars=200,
                )
                if st.button("Add to my profile") and entry.strip():

                    def remember(profile):
                        memory = profile.get("patient_memory") or {}
                        values = list(
                            dict.fromkeys(memory.get(category, []) + [entry.strip()])
                        )
                        return {"patient_memory": {**memory, category: values}}

                    store.update(remember)
                    st.success("Added to your profile.")
        if st.button("Start a new chat", icon=":material/add:"):
            new_chat()
        return
    with st.container(key="shortcuts"):
        actions = [
            ("Symptom check", "stethoscope", "assessment"),
            ("Add a report", "upload_file", "records"),
            ("Prescription", "prescriptions", "rx_reader"),
            ("Log vitals", "monitor_heart", "overview"),
        ]
        for col, (label, icon, page) in zip(st.columns(4), actions):
            if col.button(
                label,
                icon=f":material/{icon}:",
                key="quick_" + page,
                use_container_width=True,
            ):
                go(page)
    st.header("Today’s snapshot", anchor=False)
    snapshot(store.profile)
    upcoming = [
        a
        for a in store.profile.get("appointments", [])
        if a.get("date", "")[:10] >= now().date().isoformat()
    ]
    if upcoming:
        item = min(upcoming, key=lambda a: a["date"])
        st.markdown("**Next appointment**")
        text(item["date"].replace("T", " ") + " · " + item["title"])
