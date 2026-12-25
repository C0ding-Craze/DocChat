"""Saved conversations: one small JSON file each, in <data dir>/_chats/."""
import json
import os
import re
import time
import uuid
from pathlib import Path

import kbstore

_ID = re.compile(r"[0-9a-f]{12}")


def _dir(base):
    return Path(base) / "_chats"


def new_id():
    return uuid.uuid4().hex[:12]


def title_from(question):
    text = " ".join(question.split())
    return text[:48] + ("…" if len(text) > 48 else "")


def load(base, chat_id):
    """The chat, or None. The id is checked because it can arrive through the page URL."""
    if not _ID.fullmatch(chat_id or ""):
        return None
    try:
        return json.loads((_dir(base) / f"{chat_id}.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def save(base, chat, touch=True):
    d = _dir(base)
    with kbstore.LOCK:
        d.mkdir(parents=True, exist_ok=True)
        if touch or "updated" not in chat:
            chat["updated"] = time.time()
        tmp = d / f"{chat['id']}.tmp"
        tmp.write_text(json.dumps(chat, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, d / f"{chat['id']}.json")


def delete(base, chat_id):
    if _ID.fullmatch(chat_id or ""):
        (_dir(base) / f"{chat_id}.json").unlink(missing_ok=True)


def list_chats(base):
    """Newest first. Unreadable files are skipped, not fatal."""
    out = []
    for p in _dir(base).glob("*.json") if _dir(base).exists() else []:
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
            out.append({**{k: c[k] for k in ("id", "title", "kb", "updated")}, "pinned": bool(c.get("pinned"))})
        except Exception:  # noqa: BLE001
            continue
    return sorted(out, key=lambda c: c["updated"], reverse=True)
