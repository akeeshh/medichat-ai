"""Operational measurements. No messages, profile identifiers or filenames."""

import hmac
import time
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from database import setting
from ui import S, heading


def record(store, msg, question):
    event = dict(
        response_time=msg["elapsed"],
        language=S.language,
        query_word_count=len(question.split()),
        engine=msg["engine"],
        review=msg.get("verdict", "off"),
        emergency_triggered=bool(msg.get("urgent")),
        tier=(msg.get("urgency") or {}).get("tier"),
        drug_alerts=len(msg.get("drug_alerts", [])),
        memories=len(msg.get("memory_ids", [])),
        source_count=len(msg.get("sources", [])),
        timestamp=datetime.now(timezone.utc),
    )
    S.setdefault("metrics_log", {})[msg["exchange_id"]] = event
    if store.db and setting("ADMIN_PASSWORD") and not msg.get("urgent"):
        try:
            store.db.collection("medichat_queries").document(msg["exchange_id"]).set(
                event, timeout=2, retry=None
            )
        except Exception:
            pass


def rate(key, vote, store):
    if key in S.get("metrics_log", {}):
        S.metrics_log[key]["helpful"] = vote
        if store.db and setting("ADMIN_PASSWORD"):
            try:
                store.db.collection("medichat_queries").document(key).update(
                    {"helpful": vote}, timeout=2, retry=None
                )
            except Exception:
                pass


def page(store):
    heading(
        "Evaluation",
        "Response time, safety checks and patient feedback. Message text is excluded.",
    )
    dataset = "Session"
    password = setting("ADMIN_PASSWORD")
    if password and store.db:
        dataset = st.radio("Data source", ["Session", "Service"], horizontal=True)
    if dataset == "Session":
        rows = list(S.get("metrics_log", {}).values())
    else:
        if S.get("admin_until", 0) < time.time():
            with st.form("admin", clear_on_submit=True):
                attempt = st.text_input("Admin password", type="password")
                if st.form_submit_button("Unlock"):
                    if time.time() < S.get("retry_at", 0):
                        st.warning("Please wait before retrying.")
                    elif hmac.compare_digest(attempt.encode(), password.encode()):
                        S.admin_until = time.time() + 600
                        st.rerun()
                    else:
                        S.retry_at = time.time() + 10
                        st.warning("Sign-in failed.")
            return
        if st.button("Lock dashboard"):
            S.admin_until = 0
            st.rerun()
        fields = [
            "timestamp",
            "response_time",
            "engine",
            "review",
            "emergency_triggered",
            "tier",
            "drug_alerts",
            "memories",
            "source_count",
            "helpful",
            "language",
            "query_word_count",
            "confidence_pct",
        ]
        rows = [
            r.to_dict()
            for r in store.db.collection("medichat_queries")
            .select(fields)
            .order_by("timestamp", direction="DESCENDING")
            .limit(500)
            .stream()
        ]
    if not rows:
        st.info("No measurements yet.")
        return
    df = pd.DataFrame(rows)
    ratings = df["helpful"].dropna() if "helpful" in df else []
    for col, (name, value) in zip(
        st.columns(3) * 2,
        [
            ("Queries", len(rows)),
            ("Mean time", f"{df['response_time'].mean():.1f} s"),
            ("Helpful", f"{sum(ratings) / len(ratings):.0%}" if len(ratings) else "—"),
            ("Urgent alerts", sum(bool(r.get("emergency_triggered")) for r in rows)),
            ("Medicine checks", sum(r.get("drug_alerts", 0) for r in rows)),
            ("Memories", sum(r.get("memories", 0) for r in rows)),
        ],
    ):
        col.metric(name, value)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "Export measurements", df.to_csv(index=False), "evaluation.csv", "text/csv"
    )
    if dataset == "Session" and st.button("Reset session metrics"):
        S.metrics_log = {}
        st.rerun()
