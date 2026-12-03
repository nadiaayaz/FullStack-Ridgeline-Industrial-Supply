"""Load the Ridgeline product catalogue and the competitor cross-reference."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "ridgeline-quote-desk-data-pack"


@dataclass(frozen=True)
class Product:
    part_number: str
    description: str
    category: str
    unit: str
    list_price: float
    status: str
    replaced_by: str | None
    primary_warehouse: str

    @property
    def is_active(self) -> bool:
        return self.status.lower() == "active"


@dataclass(frozen=True)
class CrossRef:
    competitor: str
    competitor_part_number: str
    ridgeline_part_number: str
    notes: str
    last_verified: str | None


def normalize_part_number(value: str) -> str:
    """Canonical form for part-number lookups: upper case, no spaces."""
    return "".join(value.split()).upper()


class Catalog:
    def __init__(self, products: list[Product], cross_refs: list[CrossRef]):
        self.products = products
        self.by_part: dict[str, Product] = {p.part_number: p for p in products}
        self.xref: dict[str, list[CrossRef]] = defaultdict(list)
        for ref in cross_refs:
            self.xref[normalize_part_number(ref.competitor_part_number)].append(ref)
        # Prefixes like "APX-", "NF-", "MRD" let us spot competitor part numbers
        # that are missing from the sheet, instead of treating them as text.
        self.competitor_prefixes = sorted(
            {_prefix(ref.competitor_part_number) for ref in cross_refs}, key=lambda p: (-len(p), p)
        )
        self._competitor_by_prefix = {_prefix(r.competitor_part_number): r.competitor for r in cross_refs}

    def competitor_for(self, part_number: str) -> str | None:
        """'NF-778812' -> 'Northfield Supply', from the prefixes in the sheet."""
        pn = normalize_part_number(part_number)
        return next((self._competitor_by_prefix[p] for p in self.competitor_prefixes if pn.startswith(p)), None)

    @classmethod
    def load(cls, data_dir: Path | str = DEFAULT_DATA_DIR) -> "Catalog":
        data_dir = Path(data_dir)
        products = []
        with open(data_dir / "products.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                products.append(
                    Product(
                        part_number=row["part_number"].strip(),
                        description=row["description"].strip(),
                        category=row["category"].strip(),
                        unit=row["unit"].strip().upper(),
                        list_price=float(row["list_price"]),
                        status=row["status"].strip().lower(),
                        replaced_by=row["replaced_by"].strip() or None,
                        primary_warehouse=row["primary_warehouse"].strip(),
                    )
                )
        cross_refs = []
        with open(data_dir / "cross_reference.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cross_refs.append(
                    CrossRef(
                        competitor=row["competitor"].strip(),
                        competitor_part_number=row["competitor_part_number"].strip(),
                        ridgeline_part_number=row["ridgeline_part_number"].strip(),
                        notes=row["notes"].strip(),
                        last_verified=row["last_verified"].strip() or None,
                    )
                )
        return cls(products, cross_refs)


def _prefix(part_number: str) -> str:
    """Leading letters of a part number, with the hyphen if there is one."""
    pn = normalize_part_number(part_number)
    i = 0
    while i < len(pn) and pn[i].isalpha():
        i += 1
    if i < len(pn) and pn[i] == "-":
        i += 1
    return pn[:i]
