"""Best-effort repair of malformed JSON emitted by LLMs.

Handles the failure modes seen most often in practice:
  * markdown code fences / prose around the object
  * trailing commas
  * Python literals (True/False/None) and single-quoted strings
  * smart quotes
  * truncated output (unclosed strings, arrays or objects)
"""

from __future__ import annotations

import json
import re
from typing import Any


class JSONRepairError(ValueError):
    pass


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def _strip_fences(text: str) -> str:
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1)
    # unterminated fence
    return re.sub(r"^\s*```(?:json|JSON)?", "", text).strip()


def _slice_object(text: str) -> str:
    start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if start == -1:
        raise JSONRepairError("no JSON object found")
    return text[start:]


def _close_truncated(text: str) -> str:
    """Walk the string tracking quote/bracket state and append whatever closers are missing."""
    stack: list[str] = []
    in_str = False
    escape = False
    last_complete = 0
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
                if not stack:
                    last_complete = i + 1
                    break
    if not stack and not in_str and last_complete:
        return text[:last_complete]
    out = text
    if in_str:
        out += '"'
    out = re.sub(r",\s*$", "", out.rstrip())
    # a dangling key without value: {"a": 1, "b"   or  "b":
    out = re.sub(r':\s*$', ": null", out)
    out = re.sub(r',\s*"[^"]*"\s*$', "", out)  # dangling key without a value
    return out + "".join(reversed(stack))


def _fix_tokens(text: str) -> str:
    text = text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    text = re.sub(r",\s*([}\]])", r"\1", text)  # trailing commas
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\bNone\b", "null", text)
    # single-quoted keys/strings -> double quotes (only when there are no double quotes at all)
    if '"' not in text and "'" in text:
        text = text.replace("'", '"')
    # unquoted keys: {name: "x"}
    text = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', text)
    return text


def parse_json_lenient(raw: str) -> tuple[Any, bool]:
    """Parse ``raw`` as JSON, repairing it if necessary.

    Returns ``(obj, repaired)`` where ``repaired`` tells whether any repair was needed.
    Raises :class:`JSONRepairError` when the text cannot be salvaged.
    """
    if raw is None:
        raise JSONRepairError("empty response")
    try:
        return json.loads(raw), False
    except (json.JSONDecodeError, TypeError):
        pass
    text = _strip_fences(str(raw))
    try:
        text = _slice_object(text)
    except JSONRepairError:
        raise
    candidates = [text, _fix_tokens(text), _close_truncated(_fix_tokens(text)), _fix_tokens(_close_truncated(text))]
    for cand in candidates:
        try:
            return json.loads(cand), True
        except json.JSONDecodeError:
            continue
    raise JSONRepairError("could not repair JSON")
