"""Domain-aware text normalisation for matching RFQ descriptions to the catalogue.

Customers write "1/2-13 x 2\" gr8 hex bolts"; the catalogue says "Hex cap screw
1/2-13 x 2 in, grade 8". Both must reduce to the same spec tokens
(1/2-13, 1/2in, 2in, grade8, hex, screw) before any scoring happens.
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a an and are as at be but by for from get have i if in is it its me need of on or our
    per please same so than that thats the this to up us we what whatever with you your
    usually usual qty quantity ea each pc pcs piece pieces x approx about around some few
    both sides side above below also new like just only
    """.split()
)

# Token-level synonyms, applied after plural stripping. A value may expand to
# several tokens.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "bolt": ("screw",),
    "brg": ("bearing",),
    "pushin": ("push", "connect"),
    "pushlock": ("push", "connect"),
    "capscrew": ("cap", "screw"),
    "hyd": ("hydraulic",),
    "elem": ("element",),
    "ss": ("stainless",),
    "sst": ("stainless",),
    "fp": ("full", "port"),
    "ell": ("elbow",),
    "thk": ("thick",),
    "galv": ("galvanized",),
    "bx": ("box",),
    "cs": ("case",),
    "pk": ("pack",),
    "pkg": ("pack",),
    "large": ("size_l",),
    "lg": ("size_l",),
    "medium": ("size_m",),
    "med": ("size_m",),
    "small": ("size_s",),
    "sm": ("size_s",),
    "xlarge": ("size_xl",),
    "l": ("size_l",),
    "m": ("size_m",),
    "s": ("size_s",),
    "xl": ("size_xl",),
    "oring": ("oring",),
    "vbelt": ("vbelt", "belt"),
    "gallon": ("gal",),
}

_UNIT_WORDS = {
    "hp": "hp", "rpm": "rpm", "micron": "micron", "mic": "micron", "mil": "mil",
    "oz": "oz", "ml": "ml", "ft": "ft", "gal": "gal", "gallon": "gal", "gallons": "gal",
    "lb": "lb", "lbs": "lb", "grit": "grit", "teeth": "teeth", "ton": "ton",
    "psi": "psi", "wog": "wog", "mm": "mm", "deg": "deg", "vac": "vac",
}
_PREFIX_WORDS = ("grade", "merv", "iso", "aw", "type", "nlgi", "jic")

_FRACTION = r"\d+/\d+"
_MIXED = r"\d+-\d+/\d+"


def normalize(text: str) -> str:
    t = text.lower()
    t = t.replace("”", '"').replace("“", '"').replace("″", '"').replace("''", '"')
    t = t.replace("’", "'").replace("–", "-").replace("—", "-")
    # Mixed numbers written with a space: "1 1/2" -> "1-1/2".
    t = re.sub(r"\b(\d+)\s+(\d+/\d+)\b", r"\1-\2", t)
    # Inch marks and words: 2" / 2 in / 2 inch -> 2in. Fractions are inches too.
    t = re.sub(rf"({_MIXED}|{_FRACTION}|\d+(?:\.\d+)?)\s*(?:\"|inch(?:es)?\b|in\b\.?)", r"\1in", t)
    # 150# (pressure class) -> 150lb.  #40 (chain size) -> no40.
    t = re.sub(r"(\d)\s*#", r"\1lb", t)
    t = re.sub(r"#\s*(\d+)", r"no\1", t)
    # Numbers glued to units: "5 HP", "10 micron", "5 gal" -> 5hp, 10micron, 5gal.
    units = "|".join(sorted(_UNIT_WORDS, key=len, reverse=True))
    t = re.sub(
        rf"\b(\d+(?:\.\d+)?)\s*-?\s*({units})\b",
        lambda m: m.group(1) + _UNIT_WORDS[m.group(2)],
        t,
    )
    t = re.sub(r"\b(\d+)\s*-?\s*phase\b", r"\1phase", t)
    t = re.sub(r"\b(\d+)\s*-?\s*way\b", r"\1way", t)
    # grade 8 / gr 8 / gr.8 / gr8 -> grade8; merv 8, iso 220, aw 46, type 27, jic -08.
    t = re.sub(r"\bgr(?:ade)?\.?\s*-?\s*(\d+)\b", r"grade\1", t)
    t = re.sub(rf"\b({'|'.join(_PREFIX_WORDS)})\s*-?\s*(\d+)\b", r"\1\2", t)
    # AS568-214 -> as568 214 so a bare "214" in an RFQ can hit it.
    t = re.sub(r"\bas568\s*-?\s*(\d+)\b", lambda m: f"as568 {int(m.group(1)):03d}", t)
    # 6204-2RS / 6204 2rs / 6204-ZZ -> 6204 2rs.
    t = re.sub(r"\b(\d{4})\s*-?\s*(2rs|zz)\b", r"\1 \2", t)
    # "size L" -> size_l
    t = re.sub(r"\bsize\s+(xs|s|m|l|xl|xxl)\b", r"size_\1", t)
    # "o-ring" / "o ring" -> oring; "v-belt" / "v belt" -> vbelt
    t = re.sub(r"\bo\s*-?\s*rings?\b", "oring", t)
    t = re.sub(r"\bv\s*-?\s*belts?\b", "vbelt", t)
    # "case of 12", "box of 100", "pack of 25": keep the container word only;
    # the count is a pack size, not a spec the customer will repeat.
    t = re.sub(r"\b(case|box|pack|roll)\s+of\s+\d+(?:\s+pairs?)?\b", r"\1", t)
    return t


_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:[-/.+][a-z0-9_]+)*")
_THREAD_RE = re.compile(rf"^({_FRACTION})-(\d+)$")           # 1/2-13
_INCH_RE = re.compile(rf"^(?:{_MIXED}|{_FRACTION}|\d+(?:\.\d+)?)in$")
_BARE_FRACTION_RE = re.compile(rf"^(?:{_MIXED}|{_FRACTION})$")
_DIMS_RE = re.compile(r"^\d+(?:x\d+)+$")                    # 20x20x2


def tokens(text: str) -> list[str]:
    """Normalised tokens for matching. Order is kept; duplicates are dropped."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall(normalize(text)):
        for tok in _expand(raw):
            if tok not in out:
                out.append(tok)
    return out


def _expand(raw: str) -> list[str]:
    raw = raw.strip(".-/+")
    if not raw:
        return []
    m = _THREAD_RE.match(raw)
    if m:  # thread spec carries the nominal size too
        return [raw, m.group(1) + "in"]
    if _INCH_RE.match(raw) or _DIMS_RE.match(raw):
        return [raw]
    if _BARE_FRACTION_RE.match(raw):  # fractions without a unit are inches here
        return [raw + "in"]
    if "-" in raw or "/" in raw:
        parts = [p for p in re.split(r"[-/]", raw) if p]
        result: list[str] = []
        for p in parts:
            result.extend(_word(p, allow_single=False))
        joined = raw.replace("-", "").replace("/", "")
        if len(parts) > 1 and not joined.isdigit():
            result.extend(_word(joined, allow_single=False))
        return result
    return _word(raw, allow_single=True)


def _word(tok: str, allow_single: bool) -> list[str]:
    tok = tok.strip(".")
    if not tok or tok in STOPWORDS and tok not in SYNONYMS:
        return []
    if tok.isdigit():
        # Bare 1-2 digit numbers are almost always quantities or noise.
        return [tok] if len(tok) >= 3 else []
    if re.fullmatch(r"x\d+", tok):  # "x4" is a quantity
        return []
    if len(tok) == 1 and not (allow_single and tok in SYNONYMS):
        return []
    tok = _singular(tok)
    return list(SYNONYMS.get(tok, (tok,)))


def _singular(tok: str) -> str:
    if any(c.isdigit() for c in tok) or len(tok) <= 3:
        return tok
    if tok.endswith("xes"):
        return tok[:-2]
    if tok.endswith("ies"):
        return tok[:-3] + "y"
    if tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def is_spec_token(tok: str) -> bool:
    """Tokens that carry a size, grade or model code; a mismatch on one is disqualifying."""
    return any(c.isdigit() for c in tok) or tok in {"2rs", "zz"} or tok.startswith("size_")
