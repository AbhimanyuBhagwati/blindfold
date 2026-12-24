"""Result guard: the last line of the blindfold.

Operations are written to return metadata only, but the guard does not trust
them. Every operation result passes through here before an agent sees it:

* any string (dictionary keys included, since value domains are keyed by
  value) that contains an email address or phone number is redacted;
* long lists are truncated and the whole result is capped in size, so an
  operation can never turn into a bulk export.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .transforms import EMAIL_IN_TEXT, PHONE_IN_TEXT
from .util import jsonable

_EMAIL = re.compile(EMAIL_IN_TEXT)
_PHONE = re.compile(PHONE_IN_TEXT)
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$")

MAX_LIST = 60
MAX_CHARS = 14000


class Redactions:
    def __init__(self) -> None:
        self.count = 0


def _redact_text(text: str, r: Redactions) -> str:
    if _ISO.match(text):  # timestamps are not phone numbers
        return text
    new, n1 = _EMAIL.subn("<email>", text)
    new, n2 = _PHONE.subn("<phone>", new)
    r.count += n1 + n2
    return new


def _walk(obj: Any, r: Redactions, depth: int = 0) -> Any:
    if depth > 12:
        return "<nested too deep>"
    if isinstance(obj, str):
        return _redact_text(obj, r)
    if isinstance(obj, dict):
        return {(_redact_text(k, r) if isinstance(k, str) else k): _walk(v, r, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        items = [_walk(v, r, depth + 1) for v in obj[:MAX_LIST]]
        if len(obj) > MAX_LIST:
            items.append(f"<{len(obj) - MAX_LIST} more items truncated>")
        return items
    return obj


def guard(result: Any) -> tuple[Any, int]:
    """Returns (safe result, number of redactions)."""
    r = Redactions()
    safe = _walk(jsonable(result), r)
    text = json.dumps(safe, default=str)
    if len(text) > MAX_CHARS:
        safe = {"truncated": True, "note": f"result was {len(text)} characters; showing the first {MAX_CHARS}. "
                                          "Ask for fewer columns or a smaller limit.",
                "preview": text[:MAX_CHARS]}
    return safe, r.count
