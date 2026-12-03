"""Turn an RFQ file (email text, PDF, Excel, photo) into line items.

Everything here is deterministic except the optional photo transcription, which
only turns handwriting into plain text; the same line parser then reads it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .emails import apply_amendment, find_items
from .lineparse import LINE_REF_RE, parse_line, parse_reference, replace_spec
from .units import normalize_unit

TEXT_SUFFIXES = {".txt", ".eml"}
PDF_SUFFIXES = {".pdf"}
SHEET_SUFFIXES = {".xlsx", ".xlsm"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}

# Extraction flags that need a person.
REVIEW_FLAGS = frozenset({"quantity_missing", "quantity_unclear", "handwritten_ocr", "amendment_unresolved",
                          "ambiguous_substitution"})

# "whatever you have that's equivalent", "or equal", "something similar": the customer
# will take a substitute but has not said which. A person has to choose and confirm it.
SUBSTITUTION_RE = re.compile(
    r"\bwhatever\s+(?:you\s+have|works|is\s+close)|\b(?:or|any)\s+(?:equivalent|equiv|equal|similar)\b"
    r"|\bequivalent\b|\bsomething\s+(?:similar|close|like\s+(?:it|that))\b|\bany\s+brand\b|\bcomparable\b",
    re.IGNORECASE,
)

Transcriber = Callable[[Path], str]


@dataclass
class ExtractedLine:
    """The one structure every format is reduced to."""

    as_written: str                       # the line as the customer wrote it
    description: str                      # what to match on (quantity and unit removed)
    part_number: str | None = None        # customer/competitor/Ridgeline part number, if given
    quantity: float | int | None = None
    unit: str | None = None               # Ridgeline code when mappable (EA, BX, CS...), else as written
    unit_as_written: str | None = None
    customer_notes: list[str] = field(default_factory=list)  # remarks, notes column
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)            # what extraction did and why

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class ExtractedRFQ:
    rfq_id: str
    source_type: str                 # email | pdf | spreadsheet | image
    text: str                        # all text, for customer resolution
    sender: str | None = None
    lines: list[ExtractedLine] = field(default_factory=list)
    non_item_rows: list[str] = field(default_factory=list)
    stub_reason: str | None = None   # set when the file could not be read


def extract(path: Path | str, vocabulary: set[str] | None = None,
            transcriber: Transcriber | None = None) -> ExtractedRFQ:
    """``vocabulary`` (catalogue tokens) helps spot items in free text."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        rfq = _from_email(path.stem, path.read_text(encoding="utf-8", errors="replace"), vocabulary)
    elif suffix in PDF_SUFFIXES:
        rfq = _from_pdf(path)
    elif suffix in SHEET_SUFFIXES:
        rfq = _from_sheet(path)
    elif suffix in IMAGE_SUFFIXES:
        rfq = _from_image(path, vocabulary, transcriber)
    else:
        raise ValueError(f"unsupported RFQ file type: {path.name}")
    _resolve_references(rfq.lines)
    return rfq


# ------------------------------------------------------------------- email

def _from_email(rfq_id: str, text: str, vocabulary: set[str] | None, source_type: str = "email") -> ExtractedRFQ:
    found = find_items(text, _product_line_test(vocabulary))
    lines = [_line_from_text(raw) for raw in found.lines]
    rfq = ExtractedRFQ(rfq_id, source_type, text)
    if found.messages:
        rfq.sender = found.messages[-1].sender or None  # newest message: who sent it to us

    if found.free_text and found.messages:
        body = found.messages[found.list_message_index].body
        rfq.non_item_rows = _non_item_lines(body, found.lines)

    removed: set[int] = set()
    original = {i: ln.as_written for i, ln in enumerate(lines)}
    changed_by: dict[int, list[str]] = {}
    for msg, amendment in found.amendments:
        who = _display_name(msg.sender) or "a later message"
        live = [i for i in range(len(lines)) if i not in removed]
        hits, new_desc = apply_amendment([lines[i].description for i in live], amendment)
        hits = [live[h] for h in hits]
        if len(hits) != 1:
            rfq.non_item_rows.append(f"unapplied change from {who}: {amendment.sentence}")
            for i in hits:
                lines[i].flags.append("amendment_unresolved")
                lines[i].notes.append(f"a later message may change this line: '{amendment.sentence}'")
            continue
        line = lines[hits[0]]
        if amendment.kind == "spec":
            if new_desc is None:
                line.flags.append("amendment_unresolved")
                line.notes.append(f"could not apply change from {who}: '{amendment.sentence}'")
                continue
            # as_written states the current requirement; the original wording goes in the note.
            line.as_written = line.as_written.replace(line.description, new_desc, 1)
            line.description = new_desc
            line.flags.append("amended")
            changed_by.setdefault(hits[0], []).append(f"{who}: '{amendment.sentence}'")
        elif amendment.kind == "quantity":
            line.as_written = _replace_quantity(line.as_written, line.description, line.quantity, amendment.quantity)
            line.quantity = amendment.quantity
            line.flags = [f for f in line.flags if f not in ("quantity_missing", "quantity_unclear")]
            line.flags.append("amended")
            changed_by.setdefault(hits[0], []).append(f"{who}: '{amendment.sentence}'")
        elif amendment.kind == "remove":
            removed.add(hits[0])
            rfq.non_item_rows.append(f"removed by {who}: {line.as_written}")
        elif amendment.kind == "confirm":
            line.notes.append(f"kept as originally requested; confirmed by {who}: '{amendment.sentence}'")
    for i, changes in changed_by.items():
        lines[i].notes.insert(0, f"updated per later message from {'; '.join(changes)}; "
                                 f"originally requested: '{original[i]}'")
    rfq.lines = [ln for i, ln in enumerate(lines) if i not in removed]
    return rfq


def _replace_quantity(as_written: str, description: str, old, new) -> str:
    """Put the new quantity where the old one was written ("- qty 20" -> "- qty 40")."""
    start = as_written.find(description)
    head, tail = (as_written[: start + len(description)], as_written[start + len(description):]) if start >= 0 else ("", as_written)
    if old is not None:
        pattern = rf"\b{re.escape(f'{old:g}' if isinstance(old, float) else str(old))}\b"
        if re.search(pattern, tail):
            return head + re.sub(pattern, str(new), tail, count=1)
        if re.match(pattern, as_written):  # leading quantity: "20 ea bearings"
            return re.sub(pattern, str(new), as_written, count=1)
    return f"{as_written} - qty {new}"


# A part number at the start of a free-text line: RL159429, NF-220418, APX-FL-HE10, MRD984642.
# Sizes and model codes (6204-2RS, A42, AS568-214) do not have this shape.
LEADING_PART_RE = re.compile(r"^(RL\d{6}|[A-Z]{2,5}-[A-Z0-9-]*\d[A-Z0-9-]*|[A-Z]{2,5}\d{5,})(?=\s|,|$)")


_PARSER_REMARKS = ("quantity given", "no quantity given")  # from the parser, not the customer


def _line_from_text(raw: str) -> ExtractedLine:
    line = _parse_text_line(raw)
    m = SUBSTITUTION_RE.search(raw)
    if m:
        line.flags.append("ambiguous_substitution")
        line.notes.append(f"customer will accept a substitute ('{m.group(0)}') without saying which; "
                          "a person must choose an equivalent and confirm it with the customer")
    return line


def _parse_text_line(raw: str) -> ExtractedLine:
    p = parse_line(raw)
    part, desc = None, p.description
    m = LEADING_PART_RE.match(p.description)
    if m:
        part, desc = m.group(1), p.description[m.end():].strip(" ,;-")
    return ExtractedLine(
        as_written=p.as_written,
        description=desc,
        part_number=part,
        quantity=p.quantity,
        unit=p.unit,
        unit_as_written=p.unit_as_written,
        customer_notes=[r for r in p.remarks if not r.startswith(_PARSER_REMARKS)],
        flags=list(p.flags),
        notes=[r for r in p.remarks if r.startswith(_PARSER_REMARKS)],
    )


def _product_line_test(vocabulary: set[str] | None):
    if not vocabulary:
        return None
    from .text import tokens

    return lambda s: any(t in vocabulary for t in tokens(s))


def _non_item_lines(body: str, item_lines: list[str]) -> list[str]:
    from .emails import _content_lines

    items = set(item_lines)
    return [ln.strip() for ln in _content_lines(body) if ln not in items and ln.strip()]


def _display_name(sender: str) -> str:
    m = re.match(r'\s*"?([^"<]+?)"?\s*<', sender or "")
    return m.group(1).strip() if m else (sender or "").strip()


# --------------------------------------------------------------------- pdf

# A table row: optional line number, body (part # and description), qty, UOM.
PDF_ROW_RE = re.compile(r"^(?:(?P<line>\d{1,3})\s+)?(?P<body>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s+(?P<uom>[A-Za-z]{1,5})\s*$")
PART_TOKEN_RE = re.compile(r"^(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9][A-Za-z0-9-]{3,}$")


def _from_pdf(path: Path) -> ExtractedRFQ:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    rfq = ExtractedRFQ(path.stem, "pdf", text)
    rows = text.splitlines()
    header_at = next(
        (i for i, r in enumerate(rows) if re.search(r"\bdesc", r, re.I) and re.search(r"\bqty\b|\bquantity\b", r, re.I)),
        None,
    )
    if header_at is None:  # no table: read it like an email body
        return _from_email(path.stem, text, None, "pdf")
    has_part_column = bool(re.search(r"part|item\s*#|sku|catalog", rows[header_at], re.I))

    trailing: list[str] = []
    for row in rows[header_at + 1:]:
        m = PDF_ROW_RE.match(row.strip())
        if m and not trailing:
            body = m.group("body").strip()
            part, desc = None, body
            first, _, rest = body.partition(" ")
            if has_part_column and PART_TOKEN_RE.match(first) and rest:
                part, desc = first, rest.strip()
            rfq.lines.append(ExtractedLine(
                as_written=body, description=desc, part_number=part,
                quantity=_num(m.group("qty")), unit=normalize_unit(m.group("uom")),
                unit_as_written=m.group("uom"),
            ))
        elif row.strip():
            trailing.append(row.strip())
    if trailing:
        rfq.non_item_rows.append(" ".join(trailing))
    return rfq


# ------------------------------------------------------------- spreadsheet

COLUMN_KEYS = {
    "part": ("item #", "item no", "item", "part #", "part no", "part", "sku", "catalog", "supplier part"),
    "desc": ("desc", "description"),
    "qty": ("qty", "quantity"),
    "unit": ("uom", "unit", "u/m", "um"),
    "notes": ("note", "notes", "comment", "comments", "remarks"),
}


def _from_sheet(path: Path) -> ExtractedRFQ:
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rfq = ExtractedRFQ(path.stem, "spreadsheet", "")
    all_text: list[str] = []
    for ws in wb.worksheets:
        rows = [[_cell(v) for v in row] for row in ws.iter_rows(values_only=True)]
        all_text += [" ".join(c for c in r if c) for r in rows if any(r)]
        header_at, cols = _find_header(rows)
        if header_at is None:
            continue
        for row in rows[header_at + 1:]:
            if not any(row):
                continue
            get = lambda key: row[cols[key]] if key in cols and cols[key] < len(row) else ""  # noqa: E731
            part, desc, qty, unit, notes = get("part"), get("desc"), get("qty"), get("unit"), get("notes")
            if not qty and not part:
                rfq.non_item_rows.append(" ".join(c for c in row if c))
                continue
            line = ExtractedLine(
                as_written=" ".join(x for x in (part, desc) if x) or " ".join(c for c in row if c),
                description=desc or part,
                part_number=part or None,
                quantity=_num(qty) if re.fullmatch(r"\d+(?:\.\d+)?", qty or "") else None,
                unit=normalize_unit(unit),
                unit_as_written=unit or None,
            )
            if notes:
                line.customer_notes.append(notes)
            if line.quantity is None:
                line.flags.append("quantity_unclear" if qty else "quantity_missing")
            rfq.lines.append(line)
    rfq.text = "\n".join(all_text)
    return rfq


def _find_header(rows: list[list[str]]) -> tuple[int | None, dict[str, int]]:
    for i, row in enumerate(rows):
        cols: dict[str, int] = {}
        for j, cell in enumerate(row):
            c = cell.lower().strip(" .:")
            for key, names in COLUMN_KEYS.items():
                if key not in cols and any(c == n or c.startswith(n) for n in names):
                    cols[key] = j
                    break
        if "desc" in cols and "qty" in cols:
            return i, cols
    return None, {}


# ------------------------------------------------------------------- image

def _from_image(path: Path, vocabulary: set[str] | None, transcriber: Transcriber | None) -> ExtractedRFQ:
    if transcriber is None:
        return ExtractedRFQ(path.stem, "image", "", stub_reason=(
            f"{path.name} is a photo of a handwritten list. It was not processed: reading it properly "
            "requires OCR (handwriting recognition) to turn the image into text before the line items "
            "can be extracted and matched. Until then a person must read the photo and key in the "
            "items and the customer (run with --ocr to transcribe it automatically)."))
    try:
        text = transcriber(path)
    except Exception as exc:  # transcription is optional; fall back to a stub
        return ExtractedRFQ(path.stem, "image", "", stub_reason=(
            f"photo of a handwritten list; transcription failed ({type(exc).__name__}), "
            "so the lines must be keyed in by hand"))
    rfq = _from_email(path.stem, text, vocabulary, "image")
    rfq.sender = None
    for line in rfq.lines:
        line.flags.append("handwritten_ocr")
        line.notes.append("read from a handwritten photo; check the transcription")
    if not rfq.lines:
        rfq.stub_reason = "photo transcribed but no line items were recognised"
    return rfq


# ----------------------------------------------------------------- shared

def _resolve_references(lines: list[ExtractedLine]) -> None:
    """'same as above but 1/2"' -> the earlier line's description with the change."""
    for i, line in enumerate(lines):
        ref = parse_reference(line.description) or parse_reference(line.as_written)
        if ref is None:
            continue
        num, change = ref
        for note in line.customer_notes:  # "same spec as line 2" in a notes column
            m = LINE_REF_RE.search(note)
            if m and num is None:
                num = int(m.group(1))
        k = (num - 1) if num else i - 1
        if not (0 <= k < i):
            continue
        base = lines[k]
        if change:
            new_desc = replace_spec(base.description, change)
            if new_desc is None:
                continue  # leave it; the matcher will not guess
        else:
            new_desc = base.description
            line.part_number = base.part_number  # identical item
        line.notes.append(f"'{line.as_written}' resolved against line {k + 1}: {new_desc}")
        line.description = new_desc
        line.flags.append("resolved_reference")


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def _num(s: str) -> float | int:
    f = float(s)
    return int(f) if f.is_integer() else f
