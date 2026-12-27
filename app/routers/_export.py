"""Conversation export formats (pure functions; no database access).

Input: the conversation row and the message rows (the dicts returned by the queries in `conversations.py`).
"""

from datetime import datetime
from typing import Any

EXPORT_FORMAT = "ragllm.conversation"
EXPORT_VERSION = 1
SNIPPET_CHARS = 160

ROLE_TITLES = {"user": "User", "assistant": "Assistant"}
INTERRUPTED_LABELS = {
    "client_disconnected": "was interrupted because the connection was lost",
    "timeout": "was interrupted by a timeout",
    "error": "was interrupted by an error",
}


def _time(value: Any) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    return str(value or "")


def _one_line(text: str, limit: int = SNIPPET_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def source_line(source: dict) -> str:
    """`[1] file.md, page 3 (cited): "start of the chunk…"`"""
    where = source.get("filename") or "?"
    if source.get("page"):
        where += f", page {source['page']}"
    used = " (cited)" if source.get("used") else ""
    snippet = _one_line(source.get("snippet") or "")
    return f"[{source.get('n')}] {where}{used}" + (f': "{snippet}"' if snippet else "")


def to_json(conversation: dict, messages: list[dict], exported_at: datetime) -> dict[str, Any]:
    """Machine-readable export: the conversation fields and all messages with their sources."""
    return {
        "format": EXPORT_FORMAT,
        "version": EXPORT_VERSION,
        "exported_at": exported_at,
        "conversation": {
            key: conversation.get(key)
            for key in ("id", "title", "created_at", "updated_at", "pinned", "archived", "options")
        },
        "messages": [
            {
                "id": message["id"],
                "role": message["role"],
                "content": message["content"],
                "created_at": message["created_at"],
                "sources": message.get("sources") or [],
                "meta": message.get("meta") or {},
                "feedback": message.get("feedback"),
            }
            for message in messages
        ],
    }


def to_markdown(conversation: dict, messages: list[dict], exported_at: datetime) -> str:
    """Readable export: each message is a heading; sources and warnings go under assistant messages."""
    lines = [
        f"# {conversation['title']}",
        "",
        f"- Created: {_time(conversation.get('created_at'))}",
        f"- Last updated: {_time(conversation.get('updated_at'))}",
        f"- Exported: {_time(exported_at)}",
        f"- Messages: {len(messages)}",
    ]
    for message in messages:
        meta = message.get("meta") or {}
        title = ROLE_TITLES.get(message["role"], message["role"])
        details = [_time(message.get("created_at"))]
        if message["role"] == "assistant" and meta.get("model"):
            details.append(str(meta["model"]))
        lines += ["", f"## {title} ({', '.join(d for d in details if d)})", "", message["content"].strip()]
        if meta.get("interrupted"):
            label = INTERRUPTED_LABELS.get(meta["interrupted"], "was interrupted")
            lines += ["", f"_This answer {label}._"]
        sources = message.get("sources") or []
        if sources:
            lines += ["", "**Sources**", ""]
            lines += [f"- {source_line(source)}" for source in sources]
        warnings = meta.get("warnings") or []
        if warnings:
            lines += ["", "**Warnings**", ""]
            lines += [f"- {warning.get('message') or warning.get('type')}" for warning in warnings]
        feedback = message.get("feedback")
        if feedback:
            text = "liked" if feedback.get("rating") == "up" else "disliked"
            extra = ", ".join(str(x) for x in (feedback.get("reason"), feedback.get("comment")) if x)
            lines += ["", f"_Feedback: {text}" + (f" ({extra})" if extra else "") + "_"]
    return "\n".join(lines) + "\n"


def filename(title: str, extension: str) -> str:
    """Download name: ASCII letters, digits and hyphens only (so it can be written safely into an HTTP header)."""
    table = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    slug = "".join(ch if ch.isascii() and ch.isalnum() else "-" for ch in title.translate(table).lower())
    slug = "-".join(part for part in slug.split("-") if part)[:50] or "conversation"
    return f"{slug}.{extension}"
