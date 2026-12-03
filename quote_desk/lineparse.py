"""Parse one free-text RFQ line into quantity, unit and description.

Deterministic, regex based. Handles the shapes customers actually write:

    20 ea 6204-2RS bearings                  -> 20 EA  "6204-2RS bearings"
    RL159429 x 3                             -> 3      "RL159429"
    1/2-13 x 2" grade 8 hex bolts, 2 boxes   -> 2 BX   "1/2-13 x 2" grade 8 hex bolts"
    3 HP TEFC motor, 1800 rpm - qty 2        -> 2      "3 HP TEFC motor, 1800 rpm"
    bolts 3/8 x 1 1/2 gr5 - 300 (we usually get boxes)
                                             -> 300    "bolts 3/8 x 1 1/2 gr5", remark kept
    nitrile gloves L - a few boxes           -> ? BX   flagged quantity_unclear

Also resolves "same as above but 1/2\"" against an earlier line, and swaps one
spec for another ("make the motor 5HP not 3").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .units import QTY_UNIT_WORDS as QTY_UNITS  # "2 boxes" -> BX; one shared unit table
_UNIT_ALT = "|".join(sorted(QTY_UNITS, key=len, reverse=True))
# A number followed by one of these is a spec (3 HP, 2", 10 micron), not a quantity.
_SPEC_SUFFIX = r"(?:\"|''|in\b|inch|hp\b|mm\b|micron|mic\b|gal|lb|lbs\b|ft\b|oz\b|ml\b|rpm|psi|v\b|vac|amp|w\b|%|/|-\d|\.\d|x\d)"

BULLET_RE = re.compile(r"^\s*(?:[-*•·▪◦]|\d{1,3}[.)])\s+")
VAGUE_QTY_RE = re.compile(
    rf"(?:^|[\s,;-])(a\s+few|few|some|several|a\s+couple(?:\s+of)?|couple(?:\s+of)?|a\s+bunch\s+of)"
    rf"(?:\s+({_UNIT_ALT}))?\s*$",
    re.IGNORECASE,
)

_NUM = r"(\d+(?:\.\d+)?)"
QTY_PATTERNS = [
    # "qty 24", "qty: 2", "quantity 5"
    ("qty", re.compile(rf"[\s,;-]*\b(?:qty|quantity)\.?\s*[:=#]?\s*{_NUM}(?:\s+({_UNIT_ALT})\b)?", re.I)),
    # "... x 3", "x4", "x 2 bx" at the end of the line
    ("times", re.compile(rf"(?:^|\s)[x×*]\s*{_NUM}(?:\s*({_UNIT_ALT}))?\s*$", re.I)),
    # "... - 300", "... - 3 cases" at the end
    ("dash", re.compile(rf"\s[-–—:]\s*{_NUM}(?:\s*({_UNIT_ALT}))?\s*$", re.I)),
    # "..., 2 boxes" / "... 2 cases" at the end
    ("trailing_unit", re.compile(rf"[,;]?\s*\b{_NUM}\s*({_UNIT_ALT})\s*$", re.I)),
]
# "20 ea ...", "10 A42 v-belts": a number at the start, not followed by a spec suffix.
LEADING_QTY_RE = re.compile(rf"^{_NUM}(?!\s*{_SPEC_SUFFIX})(?:\s*({_UNIT_ALT})\b\.?)?\s+(?=\S)", re.I)

REFERENCE_RE = re.compile(
    r"^\s*(?:same|ditto)\b(?:\s+(?:as|spec\s+as))?\s*(?P<target>above|previous|prior|before|line\s*(?P<num>\d+))?"
    r"(?:\s*(?:,|but|except|only|in)\s*(?:but\s+|in\s+)?(?P<change>.+?))?\s*$",
    re.IGNORECASE,
)
LINE_REF_RE = re.compile(r"\bline\s*#?\s*(\d+)\b", re.IGNORECASE)


@dataclass
class ParsedLine:
    as_written: str
    description: str
    quantity: float | int | None
    unit: str | None
    remarks: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    unit_as_written: str | None = None


def strip_bullet(text: str) -> str:
    return BULLET_RE.sub("", text, count=1).strip()


def parse_line(text: str) -> ParsedLine:
    as_written = strip_bullet(text)
    work = as_written
    remarks = [r.strip() for r in re.findall(r"\(([^)]*)\)", work) if r.strip()]
    work = re.sub(r"\([^)]*\)", " ", work)
    work = re.sub(r"\s+", " ", work).strip()

    quantity: float | int | None = None
    unit: str | None = None
    unit_raw: str | None = None
    flags: list[str] = []

    for name, pattern in QTY_PATTERNS:
        m = pattern.search(work)
        if not m:
            continue
        if name == "times" and _is_dimension_before(work[: m.start()]):
            continue  # "3/8 x 2": a length, not "2 of them"
        quantity = _number(m.group(1))
        unit_raw = m.group(2)
        unit = QTY_UNITS.get((m.group(2) or "").lower())
        work = (work[: m.start()] + " " + work[m.end():]).strip()
        break
    else:
        m = LEADING_QTY_RE.match(work)
        if m and not _looks_like_code(m.group(1)):
            quantity = _number(m.group(1))
            unit_raw = m.group(2)
            unit = QTY_UNITS.get((m.group(2) or "").lower())
            work = work[m.end():].strip()
        else:
            m = VAGUE_QTY_RE.search(work)
            if m:
                unit_raw = m.group(2)
                unit = QTY_UNITS.get((m.group(2) or "").lower())
                remarks.append(f"quantity given as '{m.group(0).strip(' -,;')}'")
                flags.append("quantity_unclear")
                work = work[: m.start()].strip()
            else:
                flags.append("quantity_missing")
                remarks.append("no quantity given")

    if unit is None:  # "2 boxes" can sit apart from the number: "20 bearings, boxes"
        m = re.search(rf"\b({_UNIT_ALT})\s*$", work, re.I)
        if m and quantity is not None and m.group(1).lower() in {"box", "boxes", "case", "cases", "pairs"}:
            unit_raw = m.group(1)
            unit = QTY_UNITS[m.group(1).lower()]
            work = work[: m.start()].strip()

    description = re.sub(r"^[\s,;:\-–—]+|[\s,;:\-–—]+$", "", work)
    return ParsedLine(as_written, description, quantity, unit, remarks, flags, unit_raw)


def parse_reference(text: str) -> tuple[int | None, str | None] | None:
    """For a line like "same as above but 1/2\"", return (line number or None for
    'the previous line', change text or None). None when the line is not a reference."""
    m = REFERENCE_RE.match(text)
    if not m or not (m.group("target") or m.group("change")):
        return None
    num = int(m.group("num")) if m.group("num") else None
    change = (m.group("change") or "").strip(" .,") or None
    return num, change


def replace_spec(description: str, new: str, old: str | None = None) -> str | None:
    """Swap one spec in ``description`` for ``new``. Returns None if no spec of the
    same kind is found. ``old`` narrows the search ("5HP not 3": old="3")."""
    new = new.strip().strip(".,")
    kind = _spec_kind(new)
    if kind is None:
        return None
    pattern = _KIND_PATTERNS[kind]
    if old:
        old_num = re.escape(old.strip().strip(".,").rstrip('"'))
        pattern = _KIND_PATTERNS_FOR_VALUE[kind].format(v=old_num)
    m = re.search(pattern, description, re.IGNORECASE)
    if not m:
        return None
    return description[: m.start()] + _format_spec(new, kind) + description[m.end():]


# ---------------------------------------------------------------- internals

_INCH = r"(?:\d+-)?\d+/\d+(?:\s*(?:\"|in\b))?|\d+(?:\.\d+)?\s*(?:\"|in\b)"
_UNIT_KINDS = {"hp": r"hp", "micron": r"micron", "gal": r"gal(?:lon)?s?", "lb": r"(?:lb|#)",
               "rpm": r"rpm", "mm": r"mm", "ft": r"ft", "oz": r"oz", "psi": r"psi"}
_KIND_PATTERNS = {"inch": rf"(?<![\w/-])(?:{_INCH})"}
_KIND_PATTERNS_FOR_VALUE = {"inch": r"(?<![\w/-]){v}\s*(?:\"|in\b)?(?![\w/])"}
for _k, _u in _UNIT_KINDS.items():
    _KIND_PATTERNS[_k] = rf"\b\d+(?:\.\d+)?\s*-?\s*{_u}\b"
    _KIND_PATTERNS_FOR_VALUE[_k] = rf"\b{{v}}\s*-?\s*{_u}\b"


def _spec_kind(value: str) -> str | None:
    v = value.lower()
    if re.fullmatch(rf"(?:{_INCH})|(?:\d+-)?\d+/\d+", v):
        return "inch"
    for kind, unit in _UNIT_KINDS.items():
        if re.fullmatch(rf"\d+(?:\.\d+)?\s*-?\s*{unit}", v):
            return kind
    return None


def _format_spec(value: str, kind: str) -> str:
    if kind == "inch":
        return value if value.endswith(('"', "in")) else value + '"'
    m = re.match(r"(\d+(?:\.\d+)?)\s*-?\s*(.+)", value)
    return f"{m.group(1)} {m.group(2).upper() if kind == 'hp' else m.group(2)}" if m else value


def _number(s: str) -> float | int:
    f = float(s)
    return int(f) if f.is_integer() else f


def _is_dimension_before(prefix: str) -> bool:
    """True when the text before 'x N' ends in a size (3/8, 1/2-13, 1-1/2)."""
    return bool(re.search(r"(?:\d+/\d+(?:-\d+)?|\d+-\d+/\d+)\s*$", prefix.strip()))


def _looks_like_code(num: str) -> bool:
    """4+ digit leading numbers are model codes (6205 bearing), not quantities."""
    return "." not in num and len(num) >= 4
