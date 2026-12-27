"""Render only escaped text. No model-generated HTML, images or remote links."""

import re
from html import escape

import streamlit as st

from triage import EMERGENCY_MESSAGE
from ui import svg_icon

MARK = svg_icon(
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"><rect width="40" height="40" rx="13" fill="#09695f"/><path d="M8 21H15L18 11L22 29L25 19L32 19" fill="none" stroke="white" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/></svg>"""
)


def paragraphs(body):
    """Support short headings, emphasis and lists without interpreting other markup."""
    output = []
    for line in body.splitlines():
        line = escape(line.strip())
        if not line:
            continue
        line = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", line)
        if line.startswith(("- ", "* ", "• ")):
            output.append('<div class="mc-point">' + line[2:] + "</div>")
        elif re.match(r"^#{1,5} ", line) or (len(line) < 65 and line.endswith(":")):
            output.append('<div class="mc-sub">' + line.lstrip("# ") + "</div>")
        else:
            output.append("<p>" + line + "</p>")
    return "".join(output)


def render(msg):
    body = msg.get("content", "")
    user = msg.get("role") == "user"
    clock = escape(str(msg.get("ts", "")))
    if user:
        attachment = (
            '<div class="mc-file">Attachment · ' + escape(msg["file_name"]) + "</div>"
            if msg.get("file_name")
            else ""
        )
        st.html(
            f'<div class="mc-user"><div class="mc-sent">{attachment}{escape(body)}</div><div class="mc-time">You &nbsp; {clock}</div></div>'
        )
        return
    engine = escape(str(msg.get("engine", ""))).replace("Anthropic", "Claude")
    label = "Visit journal" if engine == "Journal" else "MediChat"
    level = msg.get("urgency")
    alert = ""
    if level:
        n = int(level["tier"])
        alert = f"""<div class="mc-level mc-l{n}"><strong>Urgency {n} of 5 · {escape(level["label"])}</strong><div>{escape(level["next_step"])}</div><small>{escape(level["reason"].rstrip("."))}. Level 1 is most urgent. This check can miss serious illness.</small></div>"""
    content = (
        ""
        if msg.get("urgent") and alert and body == EMERGENCY_MESSAGE
        else paragraphs(body or (EMERGENCY_MESSAGE if msg.get("urgent") else ""))
    )
    note = msg.get("verify_text")
    review = ""
    if note:
        heading = {
            "agree": "Second review · agrees",
            "correct": "Second review · correction",
            "escalate": "Second review · urgent concern",
            "unavailable": "Second review unavailable",
            "unstructured": "Second review inconclusive",
        }.get(msg.get("verdict"), "Second opinion")
        review = (
            f'<div class="mc-check"><strong>{heading}</strong>{paragraphs(note)}</div>'
        )
    warnings = ""
    if msg.get("drug_alerts"):
        warnings = (
            '<div class="mc-level mc-l2"><strong>Review with a pharmacist</strong>'
            + paragraphs("\n".join(msg["drug_alerts"]))
            + "<small>Limited interaction check. Verify before making any changes.</small></div>"
        )
    st.html(
        f"""<div class="mc-assistant"><div class="mc-by">{MARK}<strong>{label}</strong><span>{engine}</span><small>{clock}</small></div><div class="mc-reply">{alert}{content}{warnings}{review}</div></div>"""
    )
