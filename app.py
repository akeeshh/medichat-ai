"""MediChat entry point. Navigation never carries identity or triggers writes."""

import base64
import logging

import streamlit as st

import account
import appointments
import chat
import evaluation
import health
import planner
from database import Notice, Store, connection, new_id
from ui import ASSETS, BRAND, S, go, reset

st.set_page_config(
    page_title="MediChat AI", page_icon=str(ASSETS / "MediChat logo.png"), layout="wide"
)

PAGES = {
    "chat": ("Home", "home", chat.home),
    "history": ("Conversations", "forum", chat.history),
    "assessment": ("Symptom check", "stethoscope", health.assessment),
    "overview": ("Health overview", "monitor_heart", health.overview),
    "insights": ("Health trends", "monitoring", health.insights),
    "records": ("Health records", "folder_open", health.records),
    "rx_reader": (
        "Prescription reader",
        "prescriptions",
        lambda store: health.records(store, True),
    ),
    "medications": ("Health history", "pill", health.medications),
    "appointments": ("Appointments", "calendar_month", appointments.page),
    "visit": ("Visit planner", "assignment", planner.page),
    "library": ("Health library", "menu_book", health.library),
    "partners": ("Care circle", "group", account.circle),
    "settings": ("Profile & settings", "manage_accounts", account.settings),
    "eval": ("Evaluation", "analytics", evaluation.page),
    "privacy": ("Privacy & help", "help", account.privacy),
}


@st.cache_data(show_spinner=False)
def stylesheet(css, body, display):
    return css.replace("SOURCEFONT", base64.b64encode(body).decode()).replace(
        "DISPLAYFONT", base64.b64encode(display).decode()
    )


def navigation():
    with st.sidebar:
        st.html(BRAND)
        for key, (label, icon, _) in PAGES.items():
            group = {
                "chat": "Workspace",
                "overview": "My health",
                "partners": "Account",
            }.get(key)
            if group:
                st.html(f'<div class="eyebrow">{group}</div>')
            if st.button(
                label,
                icon=f":material/{icon}:",
                key="nav_" + key,
                use_container_width=True,
                type="primary" if S.page == key else "secondary",
            ):
                if key == "chat" and S.messages:
                    chat.new_chat()
                go(key)
        if S.uid:
            if st.button(
                "Sign out", icon=":material/logout:", use_container_width=True
            ):
                reset()
        elif st.button("Sign in", icon=":material/login:", use_container_width=True):
            go("settings")
        if not S.uid:
            st.caption("Guest data lasts for this session only. Refreshing clears it.")


def main():
    st.html(
        "<style>"
        + stylesheet(
            (ASSETS / "style.css").read_text(),
            (ASSETS / "fonts/source-sans-3.woff2").read_bytes(),
            (ASSETS / "fonts/manrope.woff2").read_bytes(),
        )
        + "</style>"
    )
    if "page" not in S:
        requested = (
            "eval"
            if st.query_params.get("admin")
            else st.query_params.get("mode", "chat")
        )
        S.page = requested if requested in PAGES else "chat"
    if st.query_params:
        st.query_params.clear()
    for key, value in dict(
        uid="", email="", guest={}, messages=[], compose_id=new_id(), language="English"
    ).items():
        S.setdefault(key, value)
    navigation()
    st.html('<div class="mobile-brand">' + BRAND + "</div>")
    tabs = [
        ("chat", "Home", "home"),
        ("history", "Chats", "forum"),
        ("assessment", "Check", "stethoscope"),
        ("records", "Records", "folder_open"),
        ("more", "More", "apps"),
    ]
    with st.container(key="mobilebar"):
        for col, (page, label, icon) in zip(st.columns(5), tabs):
            if col.button(
                label,
                key="mobile_" + page,
                icon=f":material/{icon}:",
                type="primary" if page == S.page else "secondary",
                use_container_width=True,
            ):
                if page == "chat" and S.messages:
                    chat.new_chat()
                go(page)
    if S.page == "more":
        st.header("All tools")
        for key, (label, icon, _) in PAGES.items():
            if st.button(
                label,
                icon=f":material/{icon}:",
                key="more_" + key,
                use_container_width=True,
            ):
                go(key)
        if S.uid and st.button("Sign out"):
            reset()
        return
    try:
        db = connection()
    except Notice as err:
        st.warning(str(err))
        db = None
    except Exception:
        st.warning("Account storage could not connect. Check Firebase settings.")
        db = None
    store = Store(S.guest, db, S.uid)
    S.language = store.profile.get("language", "English")
    if "flash" in S:
        st.success(S.pop("flash"))
    PAGES[S.page][2](store)
    st.divider()
    st.caption(
        "For general information only. MediChat cannot diagnose or replace a clinician. In an emergency call 000 in Australia or your local emergency number."
    )


try:
    main()
except Notice as error:
    st.warning(str(error))
except Exception as error:
    logging.error("MediChat operation failed (%s)", type(error).__name__)
    st.error(
        "The operation could not be completed. Check your connection and try again."
    )
    if st.button("Return home"):
        go("chat")
