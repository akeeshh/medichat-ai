"""Account actions and opt-in, read-only Care Circle sharing."""

import json
from datetime import datetime, timezone

import streamlit as st
from firebase_admin import firestore

import clients
import memory as memories
from database import Notice, account_id, authenticate
from ui import LANGUAGES, S, go, heading, reset, text

SCOPES = {
    "vitals": "Daily measurements",
    "meds": "Medications and allergies",
    "appointments": "Appointments",
    "records": "Record summaries",
    "chats": "Conversation titles",
    "insights": "Recent averages",
}


def settings(store):
    heading(
        "Profile & settings",
        "Manage your preferences and the details you choose to remember.",
    )
    if not S.uid:
        if store.db is None:
            st.info(
                "You’re using a temporary guest profile. Account sign-in requires Firebase configuration."
            )
        else:
            st.caption(
                "Signing in clears the guest session. Download anything you need from Privacy & help first."
            )
            register = (
                st.radio("Account", ["Sign in", "Create account"], horizontal=True)
                == "Create account"
            )
            with st.form("login", clear_on_submit=True):
                name = st.text_input("First name", max_chars=60) if register else ""
                email = st.text_input("Email", max_chars=240)
                pin = st.text_input(
                    "PIN (6–8 digits)" if register else "PIN",
                    type="password",
                    max_chars=8,
                )
                confirm = (
                    st.text_input("Confirm PIN", type="password", max_chars=8)
                    if register
                    else pin
                )
                if st.form_submit_button(
                    "Create account" if register else "Sign in", type="primary"
                ):
                    if pin != confirm:
                        raise Notice("PINs do not match.")
                    uid = authenticate(store.db, email, pin, register, name)
                    reset(uid=uid, email=email.strip().lower())
    profile = store.profile
    st.subheader("Automatic memory")
    active = profile.get("auto_memory", True)
    if (
        st.toggle(
            "Remember and recall health details from chat", active, key="profile_memory"
        )
        != active
    ):
        store.patch(auto_memory=not active)
        st.rerun()
    st.caption(
        "Chat details are self-reported and may be wrong. Pausing stops automatic saving and recall. Clearing memories leaves the original messages in Conversations."
    )
    facts = list(memories.active(profile))
    if facts:
        for f in reversed(facts):
            text(
                f["at"][:10]
                + " · "
                + f["kind"].title()
                + " · "
                + f["value"]
                + " "
                + f.get("date", "")
            )
            if st.button("Forget", key="forget" + f["id"]):
                store.update(lambda p: memories.forget(p, [f["id"]]))
                st.rerun()
        with st.popover("Clear automatic memories"):
            if st.button("Confirm removal of all automatic memories"):
                store.update(lambda p: memories.forget(p, {f["id"] for f in facts}))
                st.rerun()
    else:
        st.caption("No automatic memories saved.")
    st.subheader("Your profile")
    with st.form("profile"):
        name = st.text_input("Preferred name", profile.get("name", ""), max_chars=60)
        lang = profile.get("language", "English")
        language = st.selectbox(
            "AI reply language",
            LANGUAGES,
            index=LANGUAGES.index(lang) if lang in LANGUAGES else 0,
        )
        st.caption(
            "Full profile sharing uses the separate personalisation control in chat."
        )
        memory = profile.get("patient_memory", {}) or {}
        values = {}
        for key in ("conditions", "symptoms", "medications"):
            values[key] = [
                v.strip()
                for v in st.text_area(
                    key.title() + " · one per line",
                    "\n".join(memory.get(key, [])),
                    max_chars=2000,
                ).splitlines()
                if v.strip()
            ]
        if st.form_submit_button("Save profile", type="primary"):

            def save(p):
                updated = {**(p.get("patient_memory") or {}), **values}
                return dict(
                    name=name.strip(),
                    language=language,
                    patient_memory=updated,
                    automatic_facts=list(
                        memories.active({**p, "patient_memory": updated})
                    ),
                )

            store.update(save)
            go("settings", flash="Profile saved.")
    st.subheader("Connection status")
    st.caption("AI providers · " + (", ".join(clients.providers()) or "Offline"))
    if st.button("Sign out" if S.uid else "Clear guest session"):
        reset()


def privacy(store):
    heading("Privacy & help")
    st.write(
        "Guest data is temporary. Signing in, refreshing or ending the session can clear it. Signed-in profiles, notes, messages and saved reports are stored in Firestore. A refresh requires signing in again."
    )
    st.write(
        "AI requests may include sensitive health information. A request may go to another configured provider if the first fails. AI review can send your question, context, files and draft reply to another provider or a separate model. Review provider policies before sending personal information."
    )
    st.write(
        "Auto memory starts on. It saves selected self-reported details and includes them in later chats. Pause it or forget details in Profile & settings. Deleting a chat does not delete saved facts, and forgetting a fact leaves the original chat intact. Optional personalisation can still include profile details and past questions."
    )
    st.caption("Configured providers · " + (", ".join(clients.providers()) or "None"))
    st.write(
        "Emergency checks use limited English phrases and may miss symptoms. Never rely on the app for urgent help."
    )
    if st.checkbox("Prepare a private copy of my data"):
        st.download_button(
            "Download JSON",
            json.dumps(store.export(), default=str, ensure_ascii=False),
            "medichat-export.json",
            "application/json",
        )
    if not S.uid:
        if st.button("Clear guest session"):
            reset()
    else:
        with st.expander("Delete my account"):
            st.warning(
                "Permanently deletes your profile, saved conversations and records. Disconnect your Care Circle and cancel or decline invites first."
            )
            pin = st.text_input("Confirm your PIN", type="password", max_chars=8)
            if st.button("Permanently delete account"):
                if any(
                    store.profile.get(k)
                    for k in [
                        "partner_invites_in",
                        "partner_invites_out",
                        "linked_partners",
                    ]
                ):
                    raise Notice(
                        "Remove pending invitations and linked partners first."
                    )
                authenticate(store.db, S.email, pin)
                store.db.recursive_delete(store.ref)
                reset()


def lookup(rows, key, value):
    return next((r for r in rows if r.get(key) == value), None)


def relationship(store, target, action, scopes=None):
    """Update both halves together. Accept only outstanding matching invitations."""
    if target == store.uid or not target or "/" in target:
        raise Notice("Choose another account.")
    ref = store.ref.parent.document(target)

    @firestore.transactional
    def commit(tx):
        me = store.ref.get(transaction=tx).to_dict()
        other = ref.get(transaction=tx).to_dict()
        if not me:
            raise Notice("Profile unavailable.")
        if other is None:
            if action in ("unlink", "cancel", "decline"):
                patch = {}
                for group, key in (
                    ("partner_invites_out", "target_email_hash"),
                    ("partner_invites_in", "from_email_hash"),
                    ("linked_partners", "email_hash"),
                ):
                    patch[group] = [r for r in me.get(group, []) if r[key] != target]
                tx.update(store.ref, patch)
                return
            raise Notice("This account is unavailable.")
        stamp = datetime.now(timezone.utc).isoformat()
        outgoing = action in ("invite", "cancel")
        sender, recipient = (me, other) if outgoing else (other, me)
        sender_id, recipient_id = (
            (store.uid, target) if outgoing else (target, store.uid)
        )
        sent = list(sender.get("partner_invites_out", []))
        inbox = list(recipient.get("partner_invites_in", []))
        incoming = lookup(inbox, "from_email_hash", sender_id)
        pending = lookup(sent, "target_email_hash", recipient_id)
        mine = list(me.get("linked_partners", []))
        theirs = list(other.get("linked_partners", []))
        own = lookup(mine, "email_hash", target)
        remote = lookup(theirs, "email_hash", store.uid)
        if action == "invite":
            if (
                incoming
                or pending
                or own
                or remote
                or lookup(me.get("partner_invites_in", []), "from_email_hash", target)
            ):
                raise Notice("An invitation or connection already exists.")
            inbox.append(
                dict(
                    from_email_hash=store.uid,
                    from_email=S.email,
                    from_name=me.get("name"),
                    sent_at=stamp,
                )
            )
            sent.append(
                dict(
                    target_email_hash=target,
                    target_name=other.get("name") or "Pending",
                    sent_at=stamp,
                )
            )
        if action in ("accept", "decline", "cancel"):
            if action == "accept":
                if not incoming or not pending or own or remote:
                    raise Notice("Invitation no longer available.")
                for rows, uid, p, email in [
                    (mine, target, other, incoming.get("from_email", "")),
                    (theirs, store.uid, me, S.email),
                ]:
                    rows.append(
                        dict(
                            email_hash=uid,
                            name=p.get("name") or email,
                            email=email,
                            linked_at=stamp,
                            consent_scopes={k: False for k in SCOPES},
                        )
                    )
            if incoming:
                inbox.remove(incoming)
            if pending:
                sent.remove(pending)
        if action == "unlink":
            if own:
                mine.remove(own)
            if remote:
                theirs.remove(remote)
        if action == "grant":
            if not own or not remote:
                raise Notice("Connection no longer available.")
            own["consent_scopes"] = {k: k in scopes for k in SCOPES}
        a, b = {"linked_partners": mine}, {"linked_partners": theirs}
        if action in ("invite", "cancel", "accept", "decline"):
            send, receive = (a, b) if outgoing else (b, a)
            send["partner_invites_out"] = sent
            receive["partner_invites_in"] = inbox
        tx.update(store.ref, a)
        tx.update(ref, b)

    commit(store.db.transaction())
    st.rerun()


def shared(store, uid, scope):
    from database import Store

    owner = Store({}, store.db, uid)
    link = lookup(owner.profile.get("linked_partners", []), "email_hash", store.uid)
    if not link or (link.get("consent_scopes") or {}).get(scope) is not True:
        raise Notice("This category is private.")
    data = owner.profile
    if scope == "records":
        payload = [(r["name"], r.get("summary")) for r in owner.entries("records")]
    elif scope == "chats":
        payload = [r.get("title") for r in owner.entries("conversations")]
    elif scope == "insights":
        days = [v for d, v in sorted(data.get("daily_metrics", {}).items())[-7:]]
        payload = {}
        for key in ("sleep_hours", "steps", "heart_rate_resting", "water_glasses"):
            values = [r[key] for r in days if isinstance(r.get(key), (int, float))]
            if values:
                payload[key] = round(sum(values) / len(values), 1)
    elif scope in ("vitals", "meds", "appointments"):
        payload = {
            k: data.get(k)
            for k in {
                "vitals": ["daily_metrics"],
                "meds": ["medications", "allergies"],
                "appointments": ["appointments"],
            }[scope]
        }
    else:
        raise Notice("Unknown category.")

    def audit(p):
        current = lookup(p.get("linked_partners", []), "email_hash", store.uid)
        if not current or (current.get("consent_scopes") or {}).get(scope) is not True:
            raise Notice("Permission changed.")
        row = dict(
            viewer=store.uid, scope=scope, at=datetime.now(timezone.utc).isoformat()
        )
        return {"partner_audit_log": (p.get("partner_audit_log", []) + [row])[-30:]}

    owner.update(audit)
    return payload


def circle(store):
    heading(
        "Care circle",
        "Connect with a trusted person. New connections share nothing until you choose categories.",
    )
    if not S.uid:
        st.info("Sign in to manage invitations and sharing permissions.")
        if st.button("Account settings"):
            go("settings")
        return
    p = store.profile
    email = st.text_input("Their account email")
    st.caption(
        "Email ownership is unverified. Confirm identities separately before granting access. Your name and email are visible to the recipient."
    )
    if st.button("Invite", type="primary"):
        relationship(store, account_id(email, store.db), "invite")
    for group, field, label, actions in [
        ("partner_invites_in", "from_email_hash", "from_email", ["accept", "decline"]),
        ("partner_invites_out", "target_email_hash", "target_name", ["cancel"]),
    ]:
        for row in p.get(group, []):
            text(row.get(label) or "Invitation")
            for action in actions:
                if st.button(action.title(), key=action + row[field]):
                    relationship(store, row[field], action)
    for partner in p.get("linked_partners", []):
        uid = partner["email_hash"]
        with st.container(border=True):
            text(partner.get("email") or partner.get("name"))
            scopes = st.multiselect(
                "Share my data",
                list(SCOPES),
                [
                    k
                    for k in SCOPES
                    if (partner.get("consent_scopes") or {}).get(k) is True
                ],
                format_func=SCOPES.get,
                key="share" + uid,
            )
            if st.button("Save permissions", key="grant" + uid):
                relationship(store, uid, "grant", scopes)
            scope = st.selectbox(
                "View shared category",
                list(SCOPES),
                format_func=SCOPES.get,
                key="scope" + uid,
            )
            if st.button("View read-only", key="view" + uid):
                st.json(shared(store, uid, scope))
            if st.button("Disconnect", key="unlink" + uid):
                relationship(store, uid, "unlink")
    with st.expander("Recent access to your data"):
        st.json(p.get("partner_audit_log", []))
