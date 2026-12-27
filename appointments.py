import hashlib
import re
from datetime import datetime, time
from urllib.parse import urlsplit

import requests
import streamlit as st
from icalendar import Calendar

from database import Notice, new_id, setting
from ui import S, go, heading, now, text

DEFAULT_CALENDAR_KEYWORDS = [
    "doctor",
    "dr ",
    "dr.",
    "gp ",
    "clinic",
    "hospital",
    "specialist",
    "appointment",
    "appt",
    "check-up",
    "checkup",
    "follow-up",
    "followup",
    "physio",
    "physiotherapy",
    "dentist",
    "dental",
    "optometrist",
    "optician",
    "vaccine",
    "vaccination",
    "immunisation",
    "immunization",
    "booster",
    "pathology",
    "blood test",
    "scan",
    "x-ray",
    "xray",
    "ultrasound",
    "mri",
    "ct ",
    "psychologist",
    "psychiatrist",
    "therapy",
    "counselling",
    "counseling",
    "podiatrist",
    "chiropractor",
    "osteopath",
    "dermatologist",
    "cardiologist",
    "obgyn",
    "ob/gyn",
    "gynaecologist",
    "gynecologist",
    "pediatrician",
    "paediatrician",
    "medichat",
    "consult",
    "review",
    "surgery",
    "operation",
    "procedure",
]


def fetch(url):
    url = re.sub(r"^webcal://", "https://", url, flags=re.I)
    parts = urlsplit(url)
    hosts = {
        "calendar.google.com",
        "outlook.live.com",
        "outlook.office365.com",
        "outlook.office.com",
    }
    hosts.update(
        h.strip().lower() for h in setting("CALENDAR_HOSTS").split(",") if h.strip()
    )
    apple = re.fullmatch(r"(?:p[0-9]+-)?caldav\.icloud\.com", parts.netloc.lower())
    if parts.scheme != "https" or (parts.netloc.lower() not in hosts and not apple):
        raise Notice("Use an approved HTTPS calendar provider or upload an ICS file.")
    data = bytearray()
    with requests.get(
        url, stream=True, timeout=(4, 10), allow_redirects=False
    ) as response:
        if response.status_code != 200:
            raise Notice("Could not download this calendar. Try an ICS file.")
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > 2_000_000:
                raise Notice("Calendar exceeds 2 MB.")
    return bytes(data)


def import_events(raw, zone, filter_health):
    if len(raw) > 2_000_000:
        raise Notice("Choose a calendar up to 2 MB.")
    events = []
    try:
        for e in Calendar.from_ical(raw).walk("VEVENT"):
            if not e.get("DTSTART"):
                continue
            date = e.decoded("DTSTART")
            if isinstance(date, datetime):
                if date.tzinfo:
                    date = date.astimezone(zone).replace(tzinfo=None)
                date = date.isoformat(timespec="minutes")
            else:
                date = date.isoformat()
            title = str(e.get("SUMMARY", "Appointment"))[:100]
            location = str(e.get("LOCATION", ""))[:120]
            if filter_health and not any(
                w
                in (
                    title + " " + location + " " + str(e.get("DESCRIPTION", ""))
                ).lower()
                for w in DEFAULT_CALENDAR_KEYWORDS
            ):
                continue
            uid = (
                str(e.get("UID", ""))
                or hashlib.sha256((title + date).encode()).hexdigest()
            )
            events.append(
                dict(
                    title=title,
                    date=date,
                    location=location,
                    external_uid=uid[:256],
                    source="calendar",
                    cancelled=str(e.get("STATUS", "")) == "CANCELLED",
                )
            )
    except Exception:
        raise Notice("Unable to read this calendar.") from None
    if len(events) > 500:
        raise Notice("Import up to 500 events per file.")
    return events


def merge_events(rows, events):
    result = list(rows)
    for event in events:
        old = next(
            (r for r in result if r.get("external_uid") == event["external_uid"]), {}
        )
        if old:
            result.remove(old)
        if not event["cancelled"]:
            result.append({**old, **event, "id": old.get("id") or new_id()})
    return result


def page(store):
    heading(
        "Appointments",
        "Plan visits or import your calendar. Times use your browser’s time zone.",
    )
    with st.expander("Add an appointment"):
        with st.form("appt", clear_on_submit=True):
            title = st.text_input("Appointment", max_chars=80)
            date = st.date_input("Date", now().date())
            hour = st.time_input("Time", time(9))
            doctor = st.text_input("Clinician", max_chars=80)
            location = st.text_input("Location", max_chars=120)
            notes = st.text_input("Questions to ask", max_chars=300)
            if st.form_submit_button("Save appointment", type="primary"):
                if not title.strip():
                    raise Notice("Enter a title.")
                store.edit(
                    "appointments",
                    new_id(),
                    dict(
                        title=title,
                        date=datetime.combine(date, hour).isoformat(timespec="minutes"),
                        doctor=doctor,
                        location=location,
                        notes=notes,
                    ),
                )
                st.rerun()
    settings = store.profile.get("calendar_settings") or {}
    saved = settings.get("ics_url", "")
    if saved and due(settings, now()) and not S.get("calendar_attempt"):
        S.calendar_attempt = True
        sync(store, saved, settings.get("health", True), True)
    with st.expander("Import or refresh calendar", expanded=bool(saved)):
        if saved:
            st.caption(
                "Connected · Last checked "
                + settings.get("last_sync_at", "Never")[:16].replace("T", " ")
            )
            auto = st.toggle(
                "Auto-refresh when I open Appointments",
                value=settings.get("auto_sync", True),
            )
            if auto != settings.get("auto_sync", True):
                store.patch(calendar_settings={**settings, "auto_sync": auto})
                S.calendar_attempt = False
                st.rerun()
            if st.button("Refresh now"):
                sync(store, saved, settings.get("health", True), True)
            if st.button("Disconnect calendar"):
                store.patch(calendar_settings={})
                S.calendar_attempt = False
                st.rerun()
        with st.form("feed", clear_on_submit=True):
            file = st.file_uploader("iCalendar file", type=["ics"])
            url = st.text_input("Or enter a private calendar link", type="password")
            health = st.checkbox("Health events only", True)
            remember = st.checkbox("Save this private link and refresh automatically")
            st.caption(
                "Refresh runs on opening this page when the last sync is over an hour old. A saved link can access your calendar. Recurring series import the first event only."
            )
            if st.form_submit_button("Import calendar"):
                if not file and not url.strip():
                    raise Notice("Choose a calendar first.")
                sync(store, url.strip(), health, remember, file)
    past = st.checkbox("Include past dates")
    rows = [
        r
        for r in store.profile.get("appointments", [])
        if past or r["date"][:10] >= now().date().isoformat()
    ]
    if not rows:
        st.info("No upcoming appointments.")
    for r in sorted(rows, key=lambda x: x["date"]):
        with st.container(border=True):
            text(r["date"].replace("T", " ") + " · " + r["title"])
            text(" · ".join(r[k] for k in ("doctor", "location", "notes") if r.get(k)))
            with st.popover("Remove"):
                if st.button("Confirm", key=r["id"]):
                    store.edit("appointments", r["id"])
                    st.rerun()


def due(config, stamp):
    if not config.get("auto_sync", True) or not config.get("ics_url"):
        return False
    try:
        last = datetime.fromisoformat(config["last_sync_at"])
        if last.tzinfo is None:
            last = last.replace(tzinfo=stamp.tzinfo)
        return (stamp - last).total_seconds() >= 3600
    except (KeyError, ValueError, TypeError):
        return True


def sync(store, url, health, remember, file=None):
    try:
        events = import_events(
            file.getvalue() if file else fetch(url), now().tzinfo, health
        )

        def build(p):
            patch = {"appointments": merge_events(p.get("appointments", []), events)}
            if remember and not file:
                previous = p.get("calendar_settings") or {}
                auto = (
                    previous.get("auto_sync", True)
                    if previous.get("ics_url") == url
                    else True
                )
                patch["calendar_settings"] = dict(
                    ics_url=url,
                    auto_sync=auto,
                    health=health,
                    last_sync_at=now().isoformat(),
                )
            return patch

        store.update(build)
    except Exception:
        st.warning(
            "Could not refresh the calendar. Saved appointments are unchanged. Check the feed or use an ICS file."
        )
        return
    S.calendar_attempt = False
    go("appointments", flash=f"Processed {len(events)} calendar events.")
