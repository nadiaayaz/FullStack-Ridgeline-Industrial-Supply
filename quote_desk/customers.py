"""Resolve which customer sent an RFQ, from email domains and company names.

Deterministic, no LLM. Evidence, strongest first:

* sender email domain     lortega@mesafab.example     -> "mesafab"  ~ Mesa Fabrication
* other email addresses   a buyer's address in a PDF footer or a forwarded header
* company name in text    "Clearwater Bottling Co." in a letterhead or signature

A domain label matches a company when it can be spelled from leading pieces of
the company's words, in order: "mesafab" = "mesa" + "fab"(rication),
"granitepeakmining" = "granite" + "peak" + "mining". Initials also count
("tcwd" = Tri-County Water District) at lower confidence. Ridgeline's own
domain and free-mail domains are ignored.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .catalog import DEFAULT_DATA_DIR

OWN_COMPANY_NAMES = ("Ridgeline Industrial Supply",)
FREE_MAIL_DOMAINS = frozenset({
    "gmail.com", "googlemail.com", "yahoo.com", "outlook.com", "hotmail.com", "live.com",
    "aol.com", "icloud.com", "me.com", "proton.me", "protonmail.com", "msn.com", "comcast.net",
})
# Words that are part of a legal name but carry no identity.
NAME_STOPWORDS = frozenset({"co", "inc", "llc", "ltd", "corp", "corporation", "company", "the", "and", "of"})

EMAIL_RE = re.compile(r"[\w.+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")
FROM_LINE_RE = re.compile(r"^\s*from:\s*(.+)$", re.IGNORECASE | re.MULTILINE)

FLAG_CUSTOMER_NOT_FOUND = "customer_not_found"
FLAG_CUSTOMER_CONFLICT = "customer_conflict"
FLAG_LOW_CONFIDENCE = "low_confidence"

# Evidence scores. Combined evidence of two different kinds adds COMBINE_BONUS.
SENDER_DOMAIN_FULL = 0.95
OTHER_EMAIL_PENALTY = 0.05
NAME_FULL = 0.90
NAME_WITHOUT_SUFFIX = 0.88
INITIALS = 0.70
COMBINE_BONUS = 0.05
MIN_LEAD = 0.10
REVIEW_THRESHOLD = 0.80


@dataclass(frozen=True)
class Customer:
    customer_id: str
    name: str
    region: str
    pricing_tier: str


@dataclass
class Evidence:
    kind: str        # "email_domain" or "company_name"
    score: float
    detail: str


@dataclass
class CustomerMatch:
    customer_id: str | None
    customer_name: str | None
    method: str | None           # email_domain | company_name | email_domain+company_name
    confidence: float
    needs_review: bool
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def note(self) -> str | None:
        return "; ".join(self.notes) or None

    def output_fields(self) -> dict:
        return {"customer_id": self.customer_id, "customer_name": self.customer_name}


class CustomerResolver:
    def __init__(self, customers: list[Customer], own_names: tuple[str, ...] = OWN_COMPANY_NAMES):
        self.customers = customers
        self._name_tokens = {c.customer_id: _name_tokens(c.name) for c in customers}
        self._own_tokens = [_name_tokens(n) for n in own_names]

    @classmethod
    def load(cls, data_dir: Path | str = DEFAULT_DATA_DIR) -> "CustomerResolver":
        with open(Path(data_dir) / "customers.csv", newline="", encoding="utf-8") as f:
            customers = [
                Customer(
                    customer_id=row["customer_id"].strip(),
                    name=row["name"].strip(),
                    region=row["region"].strip(),
                    pricing_tier=row["pricing_tier"].strip(),
                )
                for row in csv.DictReader(f)
            ]
        return cls(customers)

    def resolve(self, text: str, sender: str | None = None) -> CustomerMatch:
        """``text`` is the whole RFQ as text (headers included when it is an email).
        ``sender`` is the From address when the caller has it separately; otherwise
        the first From: line in ``text`` is used."""
        notes: list[str] = []
        evidence: dict[str, list[Evidence]] = {c.customer_id: [] for c in self.customers}

        sender_domain = self._sender_domain(text, sender)
        domains = [d for d in (_domain(m) for m in EMAIL_RE.findall(text)) if d]
        ordered = ([sender_domain] if sender_domain else []) + [d for d in domains if d != sender_domain]

        for i, domain in enumerate(dict.fromkeys(ordered)):
            if domain in FREE_MAIL_DOMAINS:
                notes.append(f"{domain} is a free-mail domain; not used")
                continue
            if self._is_own_domain(domain):
                continue
            penalty = 0.0 if (i == 0 and domain == sender_domain) else OTHER_EMAIL_PENALTY
            hit = False
            for c in self.customers:
                score = self._domain_score(domain, self._name_tokens[c.customer_id])
                if score:
                    hit = True
                    where = "sender" if penalty == 0 else "email in text"
                    evidence[c.customer_id].append(
                        Evidence("email_domain", score - penalty, f"{where} domain {domain} matches {c.name}")
                    )
            if not hit and domain == sender_domain:
                notes.append(f"sender domain {domain} matches no customer")

        norm_text = f" {_normalize(text)} "
        for c in self.customers:
            full = " ".join(_normalize(c.name).split())
            core = " ".join(self._name_tokens[c.customer_id])
            if f" {full} " in norm_text:
                evidence[c.customer_id].append(Evidence("company_name", NAME_FULL, f'"{c.name}" in text'))
            elif len(self._name_tokens[c.customer_id]) >= 2 and f" {core} " in norm_text:
                evidence[c.customer_id].append(
                    Evidence("company_name", NAME_WITHOUT_SUFFIX, f'"{core}" in text')
                )
            else:
                # Leading words only: "Kowalski Machine" for Kowalski Machine Works.
                words = self._name_tokens[c.customer_id]
                for n in range(len(words) - 1, 1, -1):
                    part = " ".join(words[:n])
                    if f" {part} " in norm_text:
                        score = 0.60 + (NAME_WITHOUT_SUFFIX - 0.60) * n / len(words)
                        evidence[c.customer_id].append(
                            Evidence("company_name", score, f'"{part}" in text (partial name of {c.name})')
                        )
                        break

        scored = []
        for c in self.customers:
            ev = evidence[c.customer_id]
            if not ev:
                continue
            kinds = sorted({e.kind for e in ev})
            score = max(e.score for e in ev) + (COMBINE_BONUS if len(kinds) > 1 else 0.0)
            scored.append((min(score, 0.99), c, kinds, ev))
        scored.sort(key=lambda s: (-s[0], s[1].customer_id))

        if not scored:
            return CustomerMatch(None, None, None, 0.0, True, [FLAG_CUSTOMER_NOT_FOUND],
                                 notes + ["no customer name or customer email domain found"])

        best_score, best, kinds, ev = scored[0]
        flags: list[str] = []
        notes += [e.detail for e in ev]
        if len(scored) > 1:
            others = ", ".join(f"{c.name} ({s:.2f})" for s, c, _, _ in scored[1:3])
            notes.append(f"other customers also indicated: {others}")
            flags.append(FLAG_CUSTOMER_CONFLICT)
            if best_score - scored[1][0] < MIN_LEAD:
                return CustomerMatch(None, None, None, 0.0, True, flags, notes)
        if best_score < REVIEW_THRESHOLD:
            flags.append(FLAG_LOW_CONFIDENCE)
        return CustomerMatch(
            customer_id=best.customer_id,
            customer_name=best.name,
            method="+".join(kinds),
            confidence=best_score,
            needs_review=bool(flags),
            flags=flags,
            notes=notes,
        )

    # ------------------------------------------------------------ internals

    @staticmethod
    def _sender_domain(text: str, sender: str | None) -> str | None:
        source = sender
        if not source:
            m = FROM_LINE_RE.search(text)
            source = m.group(1) if m else None
        if not source:
            return None
        m = EMAIL_RE.search(source)
        return _domain(m.group(1)) if m else None

    def _is_own_domain(self, domain: str) -> bool:
        return any(_label_coverage(label, own) for label in _labels(domain) for own in self._own_tokens)

    @staticmethod
    def _domain_score(domain: str, name_tokens: tuple[str, ...]) -> float:
        best = 0.0
        for label in _labels(domain):
            coverage = _label_coverage(label, name_tokens)
            if coverage:
                best = max(best, 0.60 + (SENDER_DOMAIN_FULL - 0.60) * coverage)
            elif len(label) >= 3 and label == "".join(t[0] for t in name_tokens):
                best = max(best, INITIALS)
        return best


def _normalize(text: str) -> str:
    text = text.lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", text)


@lru_cache(maxsize=None)
def _name_tokens(name: str) -> tuple[str, ...]:
    return tuple(t for t in _normalize(name).split() if t not in NAME_STOPWORDS)


def _domain(raw: str) -> str | None:
    d = raw.lower().strip(".")
    return d or None


def _labels(domain: str) -> list[str]:
    """Candidate identity labels: every label except the TLD, hyphens removed.
    mail.mesafab.example -> ["mail", "mesafab"]"""
    parts = domain.split(".")
    return [p.replace("-", "") for p in parts[:-1] if p and p != "www"]


def _label_coverage(label: str, name_tokens: tuple[str, ...]) -> float:
    """Fraction of the company's words used to spell ``label`` from their leading
    pieces, in order (the first word is required; later ones may be skipped).
    0.0 when the label cannot be spelled that way."""
    if not label or not name_tokens:
        return 0.0
    best = 0.0

    def walk(i: int, j: int, used: int) -> None:
        nonlocal best
        if i == len(label):
            best = max(best, used / len(name_tokens))
            return
        if j == len(name_tokens):
            return
        tok = name_tokens[j]
        shortest = min(len(tok), 3)
        for k in range(len(tok), shortest - 1, -1):
            if label.startswith(tok[:k], i):
                walk(i + k, j + 1, used + 1)
        if j > 0:
            walk(i, j + 1, used)

    walk(0, 0, 0)
    return best
