import base64
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from documents import pdf

S = st.session_state
ASSETS = Path(__file__).parent / "assets"
LANGUAGES = ["English", "Tamil", "Sinhala", "Hindi", "Malayalam"]


def svg_icon(svg):
    return (
        '<img alt="" src="data:image/svg+xml;base64,'
        + base64.b64encode(svg.encode()).decode()
        + '">'
    )


BRAND = (
    """<div class="brand">"""
    + svg_icon("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none">
<rect width="40" height="40" rx="13" fill="#08695f"/>
<path d="M10 21H15L18 12L22 28L25 19L30 19" stroke="white" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
</svg>""")
    + """MediChat <b>AI</b></div>"""
)


def now():
    try:
        return datetime.now(ZoneInfo(st.context.timezone))
    except (KeyError, TypeError, AttributeError, ValueError):
        return datetime.now(timezone.utc)


def stamp():
    return now().strftime("%d %b %Y, %H:%M %Z")


def go(page, **changes):
    S.update(page=page, **changes)
    st.rerun()


def reset(**values):
    S.clear()
    S.update(values)
    st.rerun()


def heading(title, note=""):
    st.title(title, anchor=False)
    if note:
        st.caption(note)


def hero(name):
    period = (
        "morning" if now().hour < 12 else "afternoon" if now().hour < 18 else "evening"
    )
    greeting = (
        "Good "
        + period
        + (", " + escape(name.split()[0][:18]) if name.strip() else "")
        + "."
    )
    art = base64.b64encode((ASSETS / "valley.svg").read_bytes()).decode()
    st.html(f"""<div class="top"><strong>{now():%A, %d %B %Y}</strong><span class="pill">{"Signed in" if S.uid else "Guest session"}</span></div>
        <div class="hero" style="background-image:url(data:image/svg+xml;base64,{art})">
        <h1>{greeting}</h1><p>How are you feeling today?</p></div>""")


def exports(title, sections, key):
    sections = list(sections)
    text = "\n\n".join(f"{label}\n{body}" for label, body, _ in sections)
    a, b = st.columns(2)
    if any(ord(c) > 255 and c not in "’–" for c in text):
        st.caption("Use the text file to preserve all scripts and special characters.")
    a.download_button(
        "Download PDF",
        pdf(title, stamp(), sections),
        key + ".pdf",
        "application/pdf",
        key=key + "_pdf",
        icon=":material/picture_as_pdf:",
        use_container_width=True,
    )
    b.download_button(
        "Download text",
        text.encode(),
        key + ".txt",
        "text/plain",
        key=key + "_text",
        icon=":material/description:",
        use_container_width=True,
    )


def text(value):
    # Prevent external image requests from model replies, imported files and chat history.
    st.text(str(value or ""))


def urgency(result):
    if not result:
        return
    from triage import describe

    display = (
        st.error
        if result["tier"] == 1
        else st.warning
        if result["tier"] <= 3
        else st.info
    )
    display(describe(result))
    st.caption(
        "Rule-based estimate · 1 is most urgent. It can miss serious illness. Seek help if worried or worsening."
    )


def drug_notice(items):
    if items:
        st.warning(
            "Possible medicine concern. Review with a pharmacist before making changes. This check is incomplete."
        )
        for item in items:
            text(item)
