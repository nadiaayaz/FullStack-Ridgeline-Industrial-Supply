"""Email RFQs: split a thread into messages, find the item list, apply later changes.

A forwarded chain is read oldest to newest. The newest message that contains a
list supplies the items; messages after it may change them ("make the motor 5HP
not 3", "bump the gaskets to 40", "drop the gloves"), and those changes are
applied deterministically with a small grammar. A change that matches no line,
or several, is not guessed: it is reported for review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .lineparse import BULLET_RE, replace_spec
from .text import tokens

SEPARATOR_RE = re.compile(
    r"^\s*-{2,}\s*(?:forwarded message|original message)\s*-{2,}\s*$"
    r"|^\s*on\s.+\bwrote:\s*$"
    r"|^\s*_{5,}\s*$",
    re.IGNORECASE | re.MULTILINE,
)
HEADER_RE = re.compile(r"^(from|to|cc|bcc|date|sent|subject|reply-to)\s*:\s*(.*)$", re.IGNORECASE)
CLOSING_RE = re.compile(
    r"^\s*(thanks|thank you|thx|regards|best|best regards|cheers|sincerely|sent from my)\b", re.IGNORECASE
)
PHONE_RE = re.compile(r"\(?\d{3}\)?[\s.-]\d{3}[-.]\d{4}")
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|dear|good (morning|afternoon))\b", re.IGNORECASE)


@dataclass
class Message:
    headers: dict[str, str]
    body: str

    @property
    def sender(self) -> str:
        return self.headers.get("from", "")


@dataclass
class Amendment:
    kind: str                  # "spec", "quantity", "remove", "confirm"
    target: str
    sentence: str
    new: str | None = None
    old: str | None = None
    quantity: int | float | None = None


@dataclass
class EmailItems:
    lines: list[str]                         # raw item lines, bullets stripped later
    messages: list[Message]                  # oldest first
    list_message_index: int                  # which message the list came from
    amendments: list[tuple[Message, Amendment]] = field(default_factory=list)
    free_text: bool = False                  # no bullets: lines picked by heuristics


def split_messages(text: str) -> list[Message]:
    """Messages oldest first. The top of the file is the newest message."""
    parts = SEPARATOR_RE.split(text)
    messages = [_parse_message(p) for p in parts if p and p.strip()]
    return list(reversed(messages))


def find_items(text: str, is_product_line=None) -> EmailItems:
    """Locate item lines. ``is_product_line(line) -> bool`` helps pick items out of
    free text when a message has no bullet list."""
    messages = split_messages(text)
    list_index, lines = None, []
    for i in range(len(messages) - 1, -1, -1):  # newest list wins
        bullets = [ln for ln in _content_lines(messages[i].body) if BULLET_RE.match(ln)]
        if bullets:
            list_index, lines = i, bullets
            break
    free_text = False
    if list_index is None and messages:
        list_index = len(messages) - 1
        lines = [ln for ln in _content_lines(messages[list_index].body) if _free_text_item(ln, is_product_line)]
        free_text = True
    result = EmailItems(lines, messages, list_index if list_index is not None else 0, free_text=free_text)
    for msg in messages[result.list_message_index + 1:]:
        for sentence in _sentences(msg.body):
            amendment = parse_amendment(sentence)
            if amendment:
                result.amendments.append((msg, amendment))
    return result


# Grammar for changes in later messages. Order matters: quantity before remove
# ("drop the gaskets to 20" is a quantity change, "drop the gaskets" a removal).
_TARGET = r"(?:the\s+|those\s+|that\s+)?(?P<target>[a-z][a-z0-9\s\"'/-]*?)"
AMENDMENT_PATTERNS = [
    ("spec", re.compile(
        rf"\b(?:make|change|switch)\s+{_TARGET}\s+(?:to\s+)?(?P<new>[\w./\"-]+)\s+(?:not|instead of)\s+(?:the\s+)?(?P<old>[\w./\"-]+)",
        re.I)),
    ("spec", re.compile(
        rf"\b(?:change|switch)\s+{_TARGET}\s+from\s+(?P<old>[\w./\"-]+)\s+to\s+(?P<new>[\w./\"-]+)", re.I)),
    ("quantity", re.compile(
        rf"\b(?:bump|change|increase|raise|up|reduce|lower|drop|cut|make|set|go)\s+(?:up\s+|down\s+)?{_TARGET}"
        rf"\s+(?:qty\s+|quantity\s+)?(?:up\s+|down\s+)?to\s+(?P<qty>\d+(?:\.\d+)?)\b(?!\s*(?:hp|\"|in\b|mm|micron|gal|lb))",
        re.I)),
    ("remove", re.compile(rf"\b(?:remove|drop|cancel|delete|scratch|skip|take\s+off)\s+{_TARGET}\s*$", re.I)),
    ("confirm", re.compile(rf"^\s*{_TARGET}\s+(?:is|are)\s+(?:fine|good|ok|okay|correct|right)\b", re.I)),
]


def parse_amendment(sentence: str) -> Amendment | None:
    s = re.sub(r"^\s*(?:and|also|plus|then|ok|so)\b[\s,]*", "", sentence.strip(), flags=re.I)
    s = re.sub(r"^[A-Z][a-z]+\s+-\s+", "", s)  # "Nina - make the..."
    for kind, pattern in AMENDMENT_PATTERNS:
        m = pattern.search(s)
        if not m:
            continue
        target = re.sub(r"\s+", " ", m.group("target")).strip(" ,")
        if not tokens(target):
            continue
        groups = m.groupdict()
        qty = groups.get("qty")
        return Amendment(
            kind=kind,
            target=target,
            sentence=sentence.strip(),
            new=groups.get("new"),
            old=groups.get("old"),
            quantity=(int(float(qty)) if qty and float(qty).is_integer() else float(qty)) if qty else None,
        )
    return None


def apply_amendment(descriptions: list[str], amendment: Amendment) -> tuple[list[int], str | None]:
    """Indexes of lines the amendment targets, and for a spec change the new
    description of the single target (None when it could not be applied)."""
    want = set(tokens(amendment.target))
    hits = [i for i, d in enumerate(descriptions) if want and want <= set(tokens(d))]
    if amendment.kind != "spec" or len(hits) != 1:
        return hits, None
    return hits, replace_spec(descriptions[hits[0]], amendment.new or "", amendment.old)


# ---------------------------------------------------------------- internals

def _parse_message(part: str) -> Message:
    headers: dict[str, str] = {}
    lines = part.strip("\n").splitlines()
    i = 0
    while i < len(lines) and (HEADER_RE.match(lines[i]) or (not lines[i].strip() and not headers)):
        m = HEADER_RE.match(lines[i])
        if m:
            headers.setdefault(m.group(1).lower(), m.group(2).strip())
        i += 1
    return Message(headers, "\n".join(lines[i:]).strip())


def _content_lines(body: str) -> list[str]:
    """Body lines up to the signature."""
    out = []
    for line in body.splitlines():
        if CLOSING_RE.match(line):
            break
        if line.strip():
            out.append(line.rstrip())
    return out


def _free_text_item(line: str, is_product_line) -> bool:
    s = line.strip()
    if not s or s.endswith((":", "?")) or GREETING_RE.match(s) or PHONE_RE.search(s):
        return False
    if len(s) > 120 or HEADER_RE.match(s):
        return False
    has_digit = any(c.isdigit() for c in s)
    return has_digit or bool(is_product_line and is_product_line(s))


def _sentences(body: str) -> list[str]:
    text = "\n".join(_content_lines(body)) or body
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+|,\s+(?=(?:and\s+)?(?:make|bump|change|drop|remove|add)\b)", text) if s.strip()]
