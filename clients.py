"""Provider fallback. A failed or partial answer never becomes chat history."""

import json
import re
from base64 import b64encode

from database import Notice, setting
from prompts import REVIEW, SYSTEM

KEYS = {
    "OpenAI": "OPENAI_API_KEY",
    "Anthropic": "ANTHROPIC_API_KEY",
    "Groq": "GROQ_API_KEY",
}


def providers():
    return [name for name, key in KEYS.items() if setting(key)]


def client(name):
    if name == "OpenAI":
        from openai import OpenAI as Client
    elif name == "Groq":
        from groq import Groq as Client
    else:
        from anthropic import Anthropic as Client
    return Client(api_key=setting(KEYS[name]), timeout=55, max_retries=0)


def complete(name, system, query, image, *, review_model=None):
    api = client(name)
    encoded = b64encode(image).decode() if image else ""
    if name == "Anthropic":
        content = [{"type": "text", "text": query}]
        if image:
            content.insert(
                0,
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": encoded,
                    },
                },
            )
        result = api.messages.create(
            model=setting("CLAUDE_MODEL", "claude-haiku-4-5"),
            system=system,
            messages=[dict(role="user", content=content)],
            max_tokens=2400,
        )
        if result.stop_reason != "end_turn":
            return ""
        return "\n".join(
            part.text for part in result.content if part.type == "text"
        ).strip()
    if name == "OpenAI":
        model = setting("OPENAI_MODEL", "gpt-6.1-terra-healthcare")
        if image:
            model = setting("OPENAI_VISION_MODEL", model)
        if review_model:
            model = review_model
        content = [dict(type="input_text", text=query)]
        if image:
            content.append(
                dict(
                    type="input_image",
                    image_url="data:image/jpeg;base64," + encoded,
                    detail="high",
                )
            )
        request = dict(
            store=False,
            instructions=system,
            input=[dict(role="user", content=content)],
            max_output_tokens=3000,
        )
        from openai import NotFoundError, PermissionDeniedError

        try:
            result = api.responses.create(model=model, **request)
        except (NotFoundError, PermissionDeniedError):
            if review_model:
                raise
            result = api.responses.create(model="gpt-6.1-terra", **request)
        return (
            re.sub(r"(?m)^:::.*$", "", result.output_text).strip()
            if result.status == "completed"
            else ""
        )
    model = (
        setting("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
        if image
        else setting("GROQ_MODEL", "llama-3.3-70b-versatile")
    )
    content = query
    if image:
        content = [
            dict(type="text", text=query),
            dict(
                type="image_url", image_url={"url": "data:image/jpeg;base64," + encoded}
            ),
        ]
    choice = api.chat.completions.create(
        model=model,
        messages=[
            dict(role="system", content=system),
            dict(role="user", content=content),
        ],
        max_tokens=2400,
    ).choices[0]
    return (
        (choice.message.content or "").strip() if choice.finish_reason == "stop" else ""
    )


def reviewed(response, note, label):
    """Replace a disputed draft only if a complete revision is returned."""
    try:
        report = json.loads(re.sub(r"^```(?:json)?|```$", "", note.strip(), flags=re.I))
        verdict = report["verdict"]
        reason = report["reason"].strip()
        if not reason or verdict not in ("agree", "correct", "escalate"):
            raise ValueError
        if verdict != "agree":
            replacement = report["answer"].strip()
            if not replacement:
                raise ValueError
            response["content"] = replacement
        response["verdict"] = verdict
        response["verify_text"] = label + " · " + reason
    except (ValueError, KeyError, TypeError, AttributeError):
        response["verdict"] = "unstructured"
        response["verify_text"] = (
            label
            + " · The review could not be verified. Check the original reply with a clinician."
        )
    return response


def ask(query, language="English", image=None, review=False, task=""):
    system = SYSTEM + "\n" + task + "\nReply in " + language + "."
    offered = providers()
    for provider in offered:
        try:
            answer = complete(provider, system, query, image)
        except Exception:
            continue
        if answer:
            break
    else:
        raise Notice(
            "No complete AI reply was received. Your draft is still here. Try again later."
            if offered
            else "AI is offline. Connect a provider to enable this feature."
        )
    response = dict(role="assistant", content=answer, engine=provider)
    if review:
        response.update(
            verdict="unavailable",
            verify_text="No reviewer responded. This is the first AI response only.",
        )
        for other in offered:
            if other == provider:
                continue
            try:
                note = complete(
                    other,
                    system + "\n" + REVIEW,
                    query + "\nProposed answer:\n" + answer,
                    image,
                )
                if note:
                    reviewed(
                        response, note, "Claude" if other == "Anthropic" else other
                    )
                    break
            except Exception:
                continue
        else:
            # Never present a same-vendor review as independent clinical advice.
            alternate = setting("OPENAI_REVIEW_MODEL", "gpt-6.2-sol-healthcare")
            primary = setting("OPENAI_MODEL", "gpt-6.1-terra-healthcare")
            vision = setting("OPENAI_VISION_MODEL", primary)
            if (
                provider == "OpenAI"
                and alternate
                and alternate not in {primary, vision, "gpt-6.1-terra"}
            ):
                try:
                    note = complete(
                        "OpenAI",
                        system + "\n" + REVIEW,
                        query + "\nProposed answer:\n" + answer,
                        image,
                        review_model=alternate,
                    )
                except Exception:
                    note = ""
                if note:
                    label = f"OpenAI · {alternate} · same provider, separate model"
                    if "Anthropic" in offered:
                        label = "Claude unavailable. " + label
                    reviewed(response, note, label)
    return response


def transcribe(data):
    for name, model in [
        ("Groq", "whisper-large-v3-turbo"),
        ("OpenAI", "gpt-4o-mini-transcribe"),
    ]:
        if name in providers():
            try:
                text = (
                    client(name)
                    .audio.transcriptions.create(
                        file=("note.wav", data, "audio/wav"), model=model
                    )
                    .text.strip()
                )
                if text:
                    return text[:4000]
            except Exception:
                continue
    raise Notice(
        "Could not transcribe this recording. Try recording again or type your message."
    )


TRUSTED = [
    "healthdirect.gov.au",
    "health.gov.au",
    "tga.gov.au",
    "pregnancybirthbaby.org.au",
    "nhs.uk",
    "who.int",
    "cdc.gov",
    "medlineplus.gov",
]


def reference_search(topic):
    """Search only a separate, explicit topic. No patient or conversation context."""
    import re
    from urllib.parse import urlsplit

    try:
        result = client("OpenAI").responses.create(
            model=setting("SEARCH_MODEL", "gpt-6.1-terra"),
            store=False,
            input=topic,
            tools=[dict(type="web_search", filters={"allowed_domains": TRUSTED})],
            tool_choice="required",
            max_output_tokens=2200,
            instructions="Find current public patient information for this topic. Prefer Australian sources. Give a short general educational overview under 130 words with inline source citations. Never diagnose or recommend dosing.",
        )
        sources = {}
        for block in result.output:
            for part in getattr(block, "content", []) or []:
                for a in getattr(part, "annotations", []) or []:
                    if a.type == "url_citation":
                        parsed = urlsplit(a.url)
                        if parsed.scheme == "https" and any(
                            parsed.hostname == d or parsed.hostname.endswith("." + d)
                            for d in TRUSTED
                        ):
                            sources[a.url] = a.title
        if result.status == "completed" and sources and result.output_text:
            return re.sub(
                r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", result.output_text
            ), sources
    except Exception:
        pass
    raise Notice(
        "No verified links were returned. Please try another topic or use the direct links."
    )
