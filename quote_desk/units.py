"""Units of measure: one place that maps what customers write to Ridgeline codes.

Only units with a clear Ridgeline equivalent are mapped (ea -> EA, box -> BX,
case -> CS ...). Anything else is kept as written, upper-cased, so a reviewer
sees exactly what the customer asked for. Container units such as PAIL are not
mapped globally: they equal one EA only for a product sold as that container
(see ``as_each_for``).
"""

from __future__ import annotations

# Ridgeline unit codes used in products.csv.
RIDGELINE_UNITS = {"EA", "BX", "CS", "PK", "PR", "RL", "FT"}

# What customers write (lower case) -> Ridgeline code.
UNIT_ALIASES = {
    "ea": "EA", "each": "EA", "pc": "EA", "pcs": "EA", "piece": "EA", "pieces": "EA", "unit": "EA", "units": "EA",
    "bx": "BX", "box": "BX", "boxes": "BX", "bxs": "BX",
    "cs": "CS", "case": "CS", "cases": "CS",
    "pk": "PK", "pack": "PK", "packs": "PK", "pkg": "PK", "pkgs": "PK",
    "pr": "PR", "pair": "PR", "pairs": "PR", "prs": "PR",
    "rl": "RL", "roll": "RL", "rolls": "RL",
    "ft": "FT", "foot": "FT", "feet": "FT",
}

# Containers that are one EA when the product itself is that container.
CONTAINER_WORDS = {
    "PAIL": ("pail",), "PAILS": ("pail",), "DRUM": ("drum",), "DRUMS": ("drum",),
    "CAN": ("can", "aerosol"), "CANS": ("can", "aerosol"), "CARTRIDGE": ("cartridge",),
    "CARTRIDGES": ("cartridge",), "TUBE": ("tube",), "BOTTLE": ("bottle",),
}

# Free-text quantity words ("2 boxes"). Length words are left out on purpose:
# in a description "10 ft" is a spec, not an order unit.
QTY_UNIT_WORDS = {w: u for w, u in UNIT_ALIASES.items() if u != "FT"} | {
    "pail": "PAIL", "pails": "PAIL", "drum": "DRUM", "drums": "DRUM",
}


def normalize_unit(raw: str | None) -> str | None:
    """'ea' -> 'EA', 'Boxes' -> 'BX', 'PAIL' -> 'PAIL' (kept), '' -> None."""
    if raw is None:
        return None
    u = str(raw).strip().rstrip(".")
    if not u:
        return None
    return UNIT_ALIASES.get(u.lower(), u.upper())


def is_mapped(unit: str | None) -> bool:
    return unit in RIDGELINE_UNITS


def as_each_for(unit: str | None, product_unit: str, product_description: str) -> bool:
    """True when ``unit`` (a container like PAIL) is exactly one EA of this product."""
    if unit is None or product_unit != "EA":
        return False
    words = CONTAINER_WORDS.get(unit.upper())
    desc = product_description.lower()
    return bool(words) and any(w in desc for w in words)


def compatible(unit: str | None, product_unit: str, product_description: str) -> bool:
    return unit == product_unit or as_each_for(unit, product_unit, product_description)
