import base64
import json
import re
import time
from datetime import datetime, timezone

import streamlit as st

import bubbles
import clients
import evaluation
import memory
import prompts
import rag
import safety
import triage
from database import Notice, enabled, new_id
from documents import inspect_file, record
from triage import EMERGENCY_MESSAGE
from ui import S, exports, go, heading, hero, now, text, urgency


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
    period = st.selectbox(
        "Time period", ["All", "Today", "Yesterday", "7 days", "30 days"]
    )
    if period != "All":

        def include(item):
            stamp = item.get("last_updated")
            if not isinstance(stamp, datetime):
                return False
            age = (now().date() - stamp.astimezone(now().tzinfo).date()).days
            return (
                age == 0
                if period == "Today"
                else age == 1
                if period == "Yesterday"
                else 0 <= age < int(period.split()[0])
            )

        items = [item for item in items if include(item)]
    if st.checkbox("Most messages first"):
        items.sort(key=lambda c: c.get("message_count", 0), reverse=True)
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
    history = [c for c in store.entries("conversations") if c["id"] != S.get("thread")]
    questions = []
    for c in history[:8]:
        try:
            thread = store.read("conversations", c["id"])
        except Notice:
            continue
        questions.extend(
            m.get("content", "")
            for m in reversed(thread.get("messages", [])[-12:])
            if m.get("role") == "user"
        )
    questions.extend(c.get("first_user_msg", "") for c in history[:30])
    data["past_questions"] = rag.related_history(
        question, questions, enabled("ENABLE_RAG")
    )
    return json.dumps(data, ensure_ascii=False, default=str)[:11000]


def send(store, question, file=None):
    if S.get("pending_chat"):
        raise Notice("Retry saving the last response first.")
    prior = [m.get("content", "") for m in S.messages if m.get("role") == "user"]
    started = time.monotonic()
    result = triage.assess_triage_tier(
        question, " ".join(prior[-2:]), store.profile.get("patient_memory")
    )
    urgent = bool(result and result["tier"] == 1)
    urgency(result)
    enabled_memory = store.profile.get("auto_memory", True)
    facts = memory.extract(question, now().date()) if enabled_memory else []
    existing = memory.recall(store.profile)
    stamp = now().isoformat(timespec="seconds")
    msg = dict(role="user", content=question, ts=now().strftime("%H:%M"))
    record_data = None
    if urgent:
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
        if existing:
            question_data["previously_reported_unverified"] = existing
        if result:
            question_data["minimum_urgency"] = result["next_step"]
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
        question_data["preferred_style"] = memory.style(store.profile)
        reply = clients.ask(
            json.dumps(question_data, ensure_ascii=False),
            S.language,
            image,
            S.get("review", False),
        )
        if reply.get("verdict") == "escalate":
            reply["urgent"] = True
            result = triage.score(
                1, "The second reviewer identified a possible emergency."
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
    msg["at"] = stamp
    reply.update(
        urgency=result,
        exchange_id=new_id(),
        elapsed=round(time.monotonic() - started, 2),
    )
    if not urgent:
        candidate, _ = memory.apply(store.profile, facts, "", stamp)
        if re.search(
            r"\b(take|taking|use|medication|prescribed|dose|drug|medicine|prescription|mix|interact|combine)\b",
            question,
            re.I,
        ) or safety.match_prescription(reply["content"]):
            reply["drug_alerts"] = safety.warnings(
                question + " " + reply["content"], {**store.profile, **candidate}
            )
    reply["ts"] = now().strftime("%H:%M")
    S.messages = S.messages + [msg, reply]
    S.pop("visit", None)
    S.setdefault("thread", new_id())
    S.pending_chat = {"record": record_data, "facts": facts}
    S.compose_id = new_id()
    go("chat")


def save_pending(store):
    entry = S.pending_chat.get("record")
    title = next(
        (m["content"] for m in S.messages if m["role"] == "user" and m.get("content")),
        "Visit notes",
    )
    item = dict(
        title=smart_title(title, S.messages),
        last_exchange=S.messages[-1]["exchange_id"],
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

    def build(profile):
        question = S.messages[-2]
        patch, added = memory.apply(
            profile, S.pending_chat.get("facts", []), S.thread, question["at"]
        )
        if profile.get("auto_memory", True):
            patch["style_preferences"] = memory.learn(profile, question["content"])
        last = {**S.messages[-1], "memory_ids": [f["id"] for f in added]}
        return patch, {**item, "messages": [*S.messages[:-1], last]}

    saved = store.save_exchange(S.thread, item, entry, build)
    S.messages = saved["messages"]
    del S.pending_chat
    evaluation.record(store, S.messages[-1], S.messages[-2]["content"])


def smart_title(first, messages):
    title = re.sub(
        r"^(?:hi[, ]+|hello[, ]+|please |can you |could you |i have (?:a |an )?)",
        "",
        first.strip(),
        flags=re.I,
    )
    if messages[0].get("file_name"):
        title = messages[0]["file_name"] + " · " + title
    title = " ".join(title.split()).strip()
    return title[:1].upper() + title[1:70] or "Visit notes"


def memory_status(store, msg):
    ids = msg.get("memory_ids", [])
    saved = [f for f in memory.active(store.profile) if f["id"] in ids]
    if saved:
        with st.expander(
            f"Automatically remembered · {len(saved)}", expanded=msg is S.messages[-1]
        ):
            for f in saved:
                text(f["kind"].title() + " · " + f["value"] + " " + f.get("date", ""))
            if st.button("Undo these memories", key="undo" + msg["exchange_id"]):
                store.update(lambda profile: memory.forget(profile, ids))
                st.rerun()


def feedback(store, msg):
    if (
        msg.get("urgent")
        or msg.get("engine") in ("Journal", None)
        or not msg.get("exchange_id")
    ):
        return
    key = msg["exchange_id"]
    prefs = store.profile.get("style_preferences", {})
    if key in prefs.get("rated", []):
        st.caption("Feedback recorded")
        return
    with st.container(horizontal=True, gap="small", key="rating"):
        up = st.button(
            "Helpful", icon=":material/thumb_up:", key="up" + key, type="tertiary"
        )
        down = st.button(
            "Needs work",
            icon=":material/thumb_down:",
            key="down" + key,
            type="tertiary",
        )
    vote = 1 if up else 0 if down else None
    if vote is not None:

        def update(p):
            prefs = dict(p.get("style_preferences", {}))
            rated = prefs.get("rated", [])
            if key not in rated:
                field = "thumbs_up" if vote else "thumbs_down"
                prefs[field] = prefs.get(field, 0) + 1
                prefs["liked_depth"] = (
                    prefs.get("depth", "balanced") if vote else "concise"
                )
                prefs["depth"] = prefs["liked_depth"]
                prefs["rated"] = (rated + [key])[-100:]
            return {"style_preferences": prefs}

        store.update(update)
        evaluation.rate(key, vote, store)
        st.rerun()


def conversation(store):
    sections = []
    for i, msg in enumerate(S.messages):
        me = msg.get("role") == "user"
        body = msg.get("content", "")
        picture = None
        bubbles.render(msg)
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
        if msg.get("urgency"):
            body = triage.describe(msg["urgency"]) + (
                "\n" + body if body != EMERGENCY_MESSAGE else ""
            )
        if msg.get("drug_alerts"):
            body += "\nReview with a pharmacist · " + ", ".join(msg["drug_alerts"])
        if not me and not S.get("pending_chat"):
            memory_status(store, msg)
            if i == len(S.messages) - 1:
                feedback(store, msg)
        if msg.get("verify_text"):
            body += "\nSecond opinion · " + msg["verify_text"]
        if msg.get("retrieval"):
            with st.expander(msg["retrieval"]):
                for n, source in enumerate(msg.get("sources", []), 1):
                    text(f"{n}. {source}")
        sections.append(("You" if me else "MediChat", body, picture))
    if S.get("pending_chat"):
        try:
            save_pending(store)
            st.rerun()
        except Exception as error:
            if isinstance(error, Notice):
                st.warning(str(error))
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
    with st.container(key="chatcontrols"):
        left, right = st.columns(2)
    active = store.profile.get("auto_memory", True)
    if (
        left.toggle(
            "Auto memory",
            value=active,
            key="memory_chat",
            help="Save and reuse reported facts in later AI chats. Turn off to pause automatic saving and recall.",
        )
        != active
    ):
        store.patch(auto_memory=not active)
        st.rerun()
    if (len(clients.providers()) > 1 or "OpenAI" in clients.providers()) and enabled(
        "ENABLE_DUAL_REVIEW", True
    ):
        S.review = right.toggle(
            "AI review",
            S.get("review", False),
            help="Send this question, attached files, context and draft to another provider for review. If unavailable, a different OpenAI model may review it.",
        )
    if active:
        st.caption(
            "Health details are saved and reused in AI chats. Manage them in Profile & settings."
        )
    if online:
        st.caption(
            "Review on · Your question, context, files and draft may go to a second AI provider."
            if S.get("review")
            else "Chat and files go to AI providers. Verify replies with a clinician."
        )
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
            if enabled("ENABLE_RAG"):
                S.use_search = st.checkbox(
                    "Search medical references", S.get("use_search", False)
                )
            styles = ["Adaptive", "Concise", "Detailed", "Plain language"]
            current = store.profile.get("reply_style", "Adaptive")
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
        with st.container(key="discussion"):
            heading("Your conversation")
            conversation(store)
            composer(store)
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
    recent = store.entries("conversations")[:3]
    if recent:
        with st.expander("Recent conversations"):
            for c in recent:
                label = (
                    re.sub(r"[^\w .,?!’-]", " ", c.get("title") or "").strip()
                    or "Visit notes"
                )
                if st.button(label, key="recent" + c["id"]):
                    open_chat(store.read("conversations", c["id"]))
    upcoming = [
        a
        for a in store.profile.get("appointments", [])
        if a.get("date", "")[:10] >= now().date().isoformat()
    ]
    if upcoming:
        item = min(upcoming, key=lambda a: a["date"])
        st.markdown("**Next appointment**")
        text(item["date"].replace("T", " ") + " · " + item["title"])
