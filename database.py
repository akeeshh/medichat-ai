"""Profile access. No patient data in process-wide caches or browser URLs."""

import hashlib
import hmac
import os
import re
import secrets
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import bcrypt
import streamlit as st
from firebase_admin import credentials, firestore, initialize_app
from google.api_core.exceptions import AlreadyExists


class Notice(Exception):
    """A recoverable error with a safe, patient-facing explanation."""


def setting(key, default=""):
    try:
        return st.secrets[key]
    except (FileNotFoundError, KeyError):
        return os.getenv(key, default)


def enabled(key, default=False):
    return str(setting(key, default)).lower() in ("true", "1", "yes", "on")


@st.cache_resource(show_spinner=False)
def connection():
    config = setting("firebase") or setting("firebase_service_account")
    if not config:
        return None
    import firebase_admin

    try:
        app = firebase_admin.get_app("medichat")
    except ValueError:
        app = initialize_app(credentials.Certificate(dict(config)), name="medichat")
    return firestore.client(app)


LEGACY_SALT = "medichat-default-change-me"


@st.cache_resource(show_spinner=False)
def profile_salt(_db, project):
    """Bootstrap a stable random salt for installations without a configured salt."""
    configured = setting("PROFILE_SALT")
    if configured and configured != LEGACY_SALT:
        return configured
    ref = _db.collection("medichat_config").document("identity")
    data = ref.get().to_dict()
    if data is None:
        try:
            ref.create({"salt": secrets.token_hex(32)})
        except AlreadyExists:
            pass
        data = ref.get().to_dict()
    if not data or not data.get("salt"):
        raise Notice("Account storage needs a private profile salt.")
    return data["salt"]


def account_id(email, db):
    address = email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+", address):
        raise Notice("Enter a valid email address.")
    salt = profile_salt(db, db.project)
    # Retain the original document path and its subcollections after an upgrade.
    if setting("PROFILE_SALT") in ("", LEGACY_SALT):
        legacy = hashlib.sha256((address + LEGACY_SALT).encode()).hexdigest()
        if (
            db.collection("medichat_profiles")
            .document(legacy)
            .get(field_paths=["pin_hash"])
            .exists
        ):
            return legacy
    return hashlib.sha256((address + salt).encode()).hexdigest()


def hash_pin(pin, uid):
    return bcrypt.hashpw((pin + uid).encode(), bcrypt.gensalt(rounds=12)).decode()


def verify_pin(pin, uid, stored):
    if not isinstance(stored, str) or not 4 <= len(pin) <= 8 or not pin.isdigit():
        return False
    try:
        if stored.startswith("$2"):
            return bcrypt.checkpw((pin + uid).encode(), stored.encode())
        legacy = hashlib.sha256(
            (pin + uid + (setting("PROFILE_SALT") or LEGACY_SALT)).encode()
        ).hexdigest()
        return hmac.compare_digest(stored, legacy)
    except (ValueError, TypeError):
        return False


def authenticate(db, email, pin, register=False, name=""):
    uid = account_id(email, db)
    ref = db.collection("medichat_profiles").document(uid)
    if register:
        if not re.fullmatch("[0-9]{6,8}", pin):
            raise Notice("Choose a PIN with 6 to 8 digits.")
        try:
            ref.create(
                dict(
                    email_hash=uid,
                    name=name.strip()[:60],
                    pin_hash=hash_pin(pin, uid),
                    created_at=firestore.SERVER_TIMESTAMP,
                    last_visit=firestore.SERVER_TIMESTAMP,
                    visit_count=1,
                )
            )
        except AlreadyExists:
            raise Notice("Account could not be created. Try signing in.") from None
        return uid

    @firestore.transactional
    def attempt(tx):
        data = ref.get(transaction=tx).to_dict()
        now = datetime.now(timezone.utc)
        if not data or (data.get("locked_until") and data["locked_until"] > now):
            return False
        stored = data.get("pin_hash", "")
        if not verify_pin(pin, uid, stored):
            count = data.get("failed_attempts", 0) + 1
            tx.update(
                ref,
                dict(
                    failed_attempts=count % 5,
                    locked_until=now + timedelta(minutes=10) if count >= 5 else None,
                ),
            )
            return False
        patch = dict(
            failed_attempts=0,
            locked_until=None,
            last_visit=firestore.SERVER_TIMESTAMP,
            visit_count=firestore.Increment(1),
        )
        if not stored.startswith("$2"):
            patch["pin_hash"] = hash_pin(pin, uid)
        tx.update(ref, patch)
        return True

    if not attempt(db.transaction()):
        raise Notice(
            "Sign-in failed. Check your details or wait 10 minutes after five unsuccessful attempts."
        )
    return uid


def new_id():
    return uuid4().hex


def modify(rows, key, item=None):
    result = [row for row in rows if row.get("id") != key]
    if item is not None:
        result.append(dict(item, id=key))
    return result


class Store:
    """One instance per rerun. Guest data lives only in the Streamlit session."""

    def __init__(self, guest, db=None, uid=""):
        self.guest = guest
        self.uid = uid
        self.db = db
        self.ref = None
        if uid:
            if db is None:
                raise Notice(
                    "Account storage is unavailable. Sign out and try again later."
                )
            self.ref = db.collection("medichat_profiles").document(uid)
            self.profile = self.ref.get().to_dict()
            if not self.profile:
                raise Notice("Profile unavailable. Please sign out.")
        else:
            self.profile = guest.setdefault("profile", {})

    def update(self, build):
        """Read-modify-write arrays atomically, retrying on concurrent edits."""
        if self.ref is None:
            self.profile.update(build(deepcopy(self.profile)))
            return

        @firestore.transactional
        def commit(tx):
            current = self.ref.get(transaction=tx).to_dict()
            if not current:
                raise Notice("Profile unavailable.")
            patch = build(current)
            tx.update(self.ref, patch)
            return patch

        self.profile.update(commit(self.db.transaction()))

    def patch(self, **fields):
        self.update(lambda _: fields)

    def edit(self, collection, key, item=None):
        def edit_row(profile):
            patch = {collection: modify(profile.get(collection, []), key, item)}
            # A manual replacement supersedes its original chat-derived detail.
            facts = profile.get("automatic_facts", [])
            keep = [f for f in facts if f["id"] != key or f["kind"] != collection]
            if len(keep) != len(facts):
                patch["automatic_facts"] = keep
            return patch

        self.update(edit_row)

    def entries(self, kind):
        if self.ref is None:
            rows = list(self.guest.get(kind, {}).values())
        else:
            query = self.ref.collection(kind)
            if kind == "conversations":
                query = query.select(
                    ["title", "last_updated", "message_count", "first_user_msg"]
                )
            else:
                query = query.select(
                    [
                        "name",
                        "summary",
                        "uploaded_at",
                        "file_type",
                        "record_type",
                        "size_bytes",
                        "has_file",
                    ]
                )
            rows = [dict(s.to_dict(), id=s.id) for s in query.stream()]
        if kind == "records":
            rows = rows + list(self.profile.get("health_records", []))
        field = "last_updated" if kind == "conversations" else "uploaded_at"
        return sorted(rows, key=lambda r: str(r.get(field, "")), reverse=True)

    def read(self, kind, key):
        if kind == "records":
            for r in self.profile.get("health_records", []):
                if r.get("id") == key:
                    return r
        if self.ref is None:
            data = self.guest.get(kind, {}).get(key)
        else:
            data = self.ref.collection(kind).document(key).get().to_dict()
        if data is None:
            raise Notice("This item is no longer available.")
        return dict(data, id=key)

    def write(self, kind, key, item):
        if self.ref is None:
            self.guest.setdefault(kind, {})[key] = deepcopy(dict(item, id=key))
        else:
            self.ref.collection(kind).document(key).set(item)

    def delete(self, kind, key):
        if kind == "records" and any(
            r.get("id") == key for r in self.profile.get("health_records", [])
        ):
            self.edit("health_records", key)
        elif self.ref is None:
            self.guest.get(kind, {}).pop(key, None)
        else:
            self.ref.collection(kind).document(key).delete()

    def export(self):
        private = {
            "pin_hash",
            "email_hash",
            "failed_attempts",
            "locked_until",
            "calendar_settings",
        }
        return {
            "profile": {k: v for k, v in self.profile.items() if k not in private},
            **{
                kind: [self.read(kind, row["id"]) for row in self.entries(kind)]
                for kind in ("records", "conversations")
            },
        }

    def save_exchange(self, thread, item, attachment, build):
        """Commit the profile, attachment and conversation together, even on retries."""
        if self.ref is None:
            patch, updated = build(deepcopy(self.profile))
            if attachment:
                self.write("records", attachment["id"], attachment)
            self.write("conversations", thread, updated)
            self.profile.update(patch)
            return updated
        target = self.ref.collection("conversations").document(thread)

        @firestore.transactional
        def commit(tx):
            profile = self.ref.get(transaction=tx).to_dict()
            old = target.get(transaction=tx).to_dict() or {}
            if not profile:
                raise Notice("Profile unavailable.")
            if old.get("last_exchange") == item["last_exchange"]:
                return {}, old
            if (
                old.get("message_count", len(old.get("messages", [])))
                != len(item["messages"]) - 2
            ):
                raise Notice(
                    "The conversation changed elsewhere. Reopen it before continuing."
                )
            patch, updated = build(profile)
            if patch:
                tx.update(self.ref, patch)
            if attachment:
                tx.set(
                    self.ref.collection("records").document(attachment["id"]),
                    attachment,
                )
            tx.set(target, updated, merge=True)
            return patch, updated

        patch, updated = commit(self.db.transaction())
        self.profile.update(patch)
        return updated
