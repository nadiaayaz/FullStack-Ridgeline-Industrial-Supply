"""Match one RFQ line to a Ridgeline product.

Priority, first hit wins:

1. Exact Ridgeline part number (RL + 6 digits) found in the catalogue.
2. Exact competitor part number found in the cross-reference sheet.
3. Whatever step lands on a discontinued product, ``replaced_by`` is followed to
   the active successor, which is returned with the ``discontinued_replaced`` flag.
4. Description matching: domain-normalised tokens scored against every product.
5. Optional LLM fallback, allowed to choose only among the products that
   step 4 retrieved.
6. Abstain (no part number, ``needs_review``) when the evidence is not enough.

Steps 1-4 and 6 are deterministic: same input, same catalogue, same result.
The matcher never invents a part number: every result is either a catalogue
part number or ``None``.

Every result carries the same four decision fields:
    confidence    0-1 that ``ridgeline_part_number`` is right (0.0 when abstaining)
    match_method  ridgeline_part_number | cross_reference | description | llm | None
    needs_review  True when abstaining, below ``review_threshold``, or a review flag is set
    flags         machine-readable reasons; see FLAG_* below
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Protocol

from .catalog import Catalog, CrossRef, Product, normalize_part_number
from .text import STOPWORDS, is_spec_token, tokens
from .units import as_each_for, compatible, normalize_unit

RIDGELINE_PN_RE = re.compile(r"^RL\d{6}$")

# Flags. Everything except FLAG_DISCONTINUED_REPLACED sends the line to review.
FLAG_DISCONTINUED_REPLACED = "discontinued_replaced"     # successor returned, noted as a substitution
FLAG_DISCONTINUED_NO_REPLACEMENT = "discontinued_no_replacement"
FLAG_NEEDS_HUMAN_REVIEW = "needs_human_review"           # abstained: ambiguous or unresolvable
FLAG_NOT_CARRIED = "not_carried"                         # abstained: nothing in the catalogue is close
FLAG_AMBIGUOUS_XREF = "ambiguous_cross_reference"
FLAG_XREF_CONFLICT = "cross_reference_conflict"
FLAG_CLOSE_SUBSTITUTE = "close_substitute"               # sheet says "close sub"
FLAG_PACK_QTY_DIFFERS = "pack_quantity_differs"          # sheet says "pkg qty differs"
FLAG_UNIT_MISMATCH = "unit_mismatch"
FLAG_UNIT_UNCLEAR = "unit_unclear"                       # bare quantity, product sold in packs
FLAG_LOW_CONFIDENCE = "low_confidence"                   # matched, but below review_threshold
FLAG_NOTE_CONFLICT = "customer_note_conflict"            # a spec in the customer's note disagrees

REVIEW_FLAGS = frozenset({
    FLAG_DISCONTINUED_NO_REPLACEMENT, FLAG_NEEDS_HUMAN_REVIEW, FLAG_NOT_CARRIED,
    FLAG_AMBIGUOUS_XREF, FLAG_XREF_CONFLICT, FLAG_CLOSE_SUBSTITUTE, FLAG_PACK_QTY_DIFFERS,
    FLAG_UNIT_MISMATCH, FLAG_UNIT_UNCLEAR, FLAG_LOW_CONFIDENCE, FLAG_NOTE_CONFLICT,
})

MATCH_METHODS = ("ridgeline_part_number", "cross_reference", "description", "llm")

# Lines that point at history we do not have ("same as last order").
PREVIOUS_ORDER_RE = re.compile(
    r"\b(?:same|usual)\b[^.\n]*\b(?:as|from|like)\s+(?:our\s+)?(?:last|previous|prior)\b"
    r"|\b(?:as|like)\s+(?:last|previous)\s+(?:time|order)\b"
    r"|\bthe\s+usual\b|\bas\s+usual\b|\bsame\s+as\s+(?:always|before)\b",
    re.IGNORECASE,
)
# Lines that point at another line. Extraction should resolve these before
# matching; if one reaches the matcher unresolved, it must not be guessed.
SAME_AS_LINE_RE = re.compile(
    r"\bsame\s+as\s+(?:above|previous|prior|line\s*\d+)\b|\bditto\b", re.IGNORECASE
)

# Words that say nothing about which product is wanted.
FILLER = STOPWORDS | {
    "equivalent", "equiv", "similar", "whatever", "have", "thats", "asap", "available",
    "something", "anything", "item", "part", "number", "ok", "fine", "thanks", "rush",
}

# Cross-reference sheet notes: (substring, confidence penalty, flag or None).
XREF_NOTE_RULES = (
    ("close sub", 0.20, FLAG_CLOSE_SUBSTITUTE),
    ("pkg qty differs", 0.20, FLAG_PACK_QTY_DIFFERS),
    ("dup?", 0.25, None),
)


@dataclass
class MatchConfig:
    accept_score: float = 0.60       # description score needed to auto-match
    min_margin: float = 0.10         # lead over the runner-up needed to auto-match
    full_margin: float = 0.25        # a lead this big earns full confidence for the score
    plausible_score: float = 0.30    # below this nothing in the catalogue is close
    review_threshold: float = 0.90   # confidence below this sets needs_review (chosen in evaluation/)
    llm_top_k: int = 5
    llm_max_confidence: float = 0.70
    spec_miss_factor: float = 0.55   # score multiplier per missing size/grade/model token


@dataclass
class LineRequest:
    """One extracted RFQ line. ``part_number`` and ``description`` are the
    separate columns when the source has them (PDF, Excel)."""

    as_written: str
    part_number: str | None = None
    description: str | None = None
    quantity: float | None = None
    unit: str | None = None
    notes: list[str] = field(default_factory=list)   # the customer's own remarks / notes column


@dataclass
class Candidate:
    """A ranked product. ``replaced_from`` is set when the description matched a
    discontinued product and this is its active successor."""

    product: Product
    score: float
    replaced_from: str | None = None


@dataclass
class LLMChoice:
    part_number: str | None
    confidence: float
    reason: str


class LLMChooser(Protocol):
    def choose(self, request_text: str, candidates: list[Product]) -> LLMChoice: ...


@dataclass
class MatchResult:
    ridgeline_part_number: str | None
    match_method: str | None
    confidence: float
    needs_review: bool
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def note(self) -> str | None:
        return "; ".join(self.notes) or None

    def output_fields(self) -> dict:
        """The matching fields of an output line, in the submission schema."""
        out = {
            "ridgeline_part_number": self.ridgeline_part_number,
            "match_method": self.match_method,
            "confidence": round(self.confidence, 2),
            "needs_review": self.needs_review,
            "flags": list(self.flags),
        }
        if self.note:
            out["note"] = self.note
        return out


class Matcher:
    def __init__(
        self,
        catalog: Catalog,
        llm: LLMChooser | None = None,
        config: MatchConfig | None = None,
    ):
        self.catalog = catalog
        self.llm = llm
        self.config = config or MatchConfig()
        self._index_products()

    # ------------------------------------------------------------------ API

    @property
    def vocabulary(self) -> set[str]:
        """Every normalised token the catalogue uses."""
        return set(self._df)

    def match(self, req: LineRequest) -> MatchResult:
        text = " ".join(s for s in (req.as_written, req.description) if s)
        found = self._find_part_numbers(req)
        desc_text = self._description_text(req, found)
        notes: list[str] = []

        if PREVIOUS_ORDER_RE.search(text):
            return self._abstain(
                [FLAG_NEEDS_HUMAN_REVIEW],
                ["refers to a previous order that is not in the data"],
                self.rank(desc_text, req.unit)[:3],
            )

        # 1. Ridgeline part number
        for pn in found:
            if RIDGELINE_PN_RE.match(pn):
                product = self.catalog.by_part.get(pn)
                if product:
                    return self._resolve(product, "ridgeline_part_number", 0.99, req, notes)
                notes.append(f"{pn} is not in the Ridgeline catalogue")

        # 2. Competitor part number via the cross-reference
        for pn in found:
            refs = self.catalog.xref.get(pn)
            if refs:
                return self._match_cross_reference(pn, refs, req, desc_text, notes)
        for pn in found:
            if not RIDGELINE_PN_RE.match(pn):
                who = self.catalog.competitor_for(pn)
                notes.append(f"{pn}{f' ({who} part number)' if who else ''} not in the cross-reference")

        # A description supplied by extraction means the reference was resolved.
        if SAME_AS_LINE_RE.search(req.description or req.as_written):
            return self._abstain(
                [FLAG_NEEDS_HUMAN_REVIEW],
                notes + ["refers to another line; resolve it in extraction"],
                [],
            )

        # 4-6. Description, LLM fallback, abstain
        return self._match_description(req, desc_text, notes, has_unknown_pn=bool(found))

    def rank(self, text: str, unit: str | None = None) -> list[Candidate]:
        """Score every product that shares a token with ``text``, best first.

        Discontinued products are folded into their active successor: the
        successor keeps the better of the two scores, and ``replaced_from``
        records when that score came from the discontinued description.
        """
        q = [t for t in tokens(text) if t not in FILLER]
        if not q:
            return []
        weights = {t: self._weight(t) for t in q}
        q_total = sum(weights.values())
        pool: set[str] = set()
        for t in q:
            pool.update(self._postings.get(t, ()))
        unit_norm = normalize_unit(unit)

        best: dict[str, Candidate] = {}
        for pn in sorted(pool):
            p_tokens = self._product_tokens[pn]
            matched = [t for t in q if t in p_tokens]
            q_cov = sum(weights[t] for t in matched) / q_total
            p_cov = sum(self._weight(t) for t in matched) / self._product_weight[pn]
            score = 0.8 * q_cov + 0.2 * p_cov
            for t in q:
                if t not in p_tokens and t in self._df and is_spec_token(t):
                    score *= self.config.spec_miss_factor

            product = self.catalog.by_part[pn]
            final, chain = self._follow_replacements(product)
            replaced_from = pn if chain and final.is_active else None
            target = final if replaced_from else product
            if unit_norm:
                score += 0.02 if _unit_compatible(unit_norm, target) else -0.05
            cand = Candidate(target, max(0.0, min(1.0, score)), replaced_from)

            kept = best.get(target.part_number)
            if kept is None or cand.score > kept.score:
                best[target.part_number] = cand
        ranked = list(best.values())
        ranked.sort(key=lambda c: (-c.score, c.product.part_number))
        return ranked

    # ------------------------------------------------------------ internals

    def _index_products(self) -> None:
        self._product_tokens: dict[str, set[str]] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._df: dict[str, int] = defaultdict(int)
        for p in self.catalog.products:
            toks = set(tokens(p.description))
            self._product_tokens[p.part_number] = toks
            for t in toks:
                self._postings[t].add(p.part_number)
                self._df[t] += 1
        n = len(self.catalog.products)
        self._n = n
        # Out-of-vocabulary words count as fairly rare: a word the catalogue never
        # uses ("chlorine", "forklift") is strong evidence against every product.
        self._oov_weight = math.log(1 + n / 2)
        self._product_weight = {
            pn: sum(self._weight(t) for t in toks) or 1.0
            for pn, toks in self._product_tokens.items()
        }

    def _weight(self, tok: str) -> float:
        df = self._df.get(tok)
        w = math.log(1 + self._n / df) if df else self._oov_weight
        return w * 1.5 if is_spec_token(tok) else w

    def _find_part_numbers(self, req: LineRequest) -> list[str]:
        """Ridgeline and competitor part numbers in the line, explicit column first."""
        found: list[str] = []
        if req.part_number and req.part_number.strip():
            found.append(normalize_part_number(req.part_number))
        for source in (req.as_written, req.description):
            for raw in re.split(r"[\s,;()\[\]]+", source or ""):
                pn = normalize_part_number(raw.strip(".:#"))
                if pn and pn not in found and self._looks_like_part_number(pn):
                    found.append(pn)
        return found

    def _looks_like_part_number(self, pn: str) -> bool:
        if RIDGELINE_PN_RE.match(pn) or pn in self.catalog.xref:
            return True
        return any(
            pn.startswith(prefix) and len(pn) >= len(prefix) + 3 and any(c.isdigit() for c in pn)
            for prefix in self.catalog.competitor_prefixes
        )

    @staticmethod
    def _description_text(req: LineRequest, found: list[str]) -> str:
        text = req.description if req.description else req.as_written
        for pn in found:
            text = re.sub(re.escape(pn), " ", text, flags=re.IGNORECASE)
        return text

    def _match_cross_reference(
        self, pn: str, refs: list[CrossRef], req: LineRequest, desc_text: str, notes: list[str]
    ) -> MatchResult:
        targets = {r.ridgeline_part_number: r for r in refs}
        ranked = self.rank(desc_text, req.unit)
        score_of = {c.product.part_number: c.score for c in ranked}
        for c in ranked:  # a discontinued target is scored through its successor
            if c.replaced_from:
                score_of.setdefault(c.replaced_from, c.score)

        if len(targets) > 1:
            # Same competitor part mapped to several Ridgeline parts: let the
            # description decide, or abstain.
            options = sorted(targets, key=lambda t: (-score_of.get(t, 0.0), t))
            best, second = options[0], options[1]
            lead = score_of.get(best, 0.0) - score_of.get(second, 0.0)
            listing = ", ".join(options)
            if score_of.get(best, 0.0) >= self.config.accept_score and lead >= self.config.min_margin:
                notes.append(f"{pn} maps to {listing}; description selects {best}")
                return self._from_xref(pn, targets[best], req, notes, base=0.85)
            return self._abstain(
                [FLAG_NEEDS_HUMAN_REVIEW, FLAG_AMBIGUOUS_XREF],
                notes + [f"{pn} maps to several Ridgeline parts ({listing})"],
                [Candidate(self.catalog.by_part[t], score_of.get(t, 0.0))
                 for t in options if t in self.catalog.by_part],
            )

        ref = refs[0]
        target = self.catalog.by_part.get(ref.ridgeline_part_number)
        if target is None:
            notes.append(f"cross-reference {pn} -> {ref.ridgeline_part_number} is not in the catalogue")
            return self._match_description(req, desc_text, notes, has_unknown_pn=True)

        # Cross-check against the customer's own description when there is one.
        final_target, _ = self._follow_replacements(target)
        if ranked and ranked[0].product.part_number not in (target.part_number, final_target.part_number):
            best = ranked[0]
            target_score = score_of.get(target.part_number, 0.0)
            if (
                best.score >= self.config.accept_score
                and target_score < 0.5
                and best.score - target_score >= self.config.min_margin
            ):
                notes.append(
                    f"cross-reference says {target.part_number} but the description fits "
                    f"{best.product.part_number} ({best.product.description})"
                )
                return self._from_xref(pn, ref, req, notes, base=0.6, extra_flags=[FLAG_XREF_CONFLICT])
        return self._from_xref(pn, ref, req, notes)

    def _from_xref(
        self,
        pn: str,
        ref: CrossRef,
        req: LineRequest,
        notes: list[str],
        base: float = 0.95,
        extra_flags: list[str] | None = None,
    ) -> MatchResult:
        confidence = base
        flags = list(extra_flags or [])
        product = self.catalog.by_part[ref.ridgeline_part_number]
        agree, _ = self._note_specs(req, product)
        if ref.notes and ref.notes.lower().startswith("check") and agree:
            notes.append(f"cross-reference note '{ref.notes}' is answered by the customer's "
                         f"'{agree[0]}', which agrees with {product.part_number}")
        elif ref.notes:
            notes.append(f"cross-reference note: {ref.notes}")
            for key, penalty, flag in XREF_NOTE_RULES:
                if key in ref.notes.lower():
                    confidence -= penalty
                    if flag:
                        flags.append(flag)
                    break
            else:
                confidence -= 0.05
        if not ref.last_verified:
            confidence -= 0.03
            notes.append(f"cross-reference {pn} has no verification date")
        return self._resolve(product, "cross_reference", confidence, req, notes, flags=flags)

    def _match_description(
        self, req: LineRequest, desc_text: str, notes: list[str], has_unknown_pn: bool
    ) -> MatchResult:
        cfg = self.config
        meaningful = [t for t in tokens(desc_text) if t not in FILLER]
        if not meaningful:
            reason = "part number not recognised and no description" if has_unknown_pn else "no description"
            return self._abstain([FLAG_NEEDS_HUMAN_REVIEW], notes + [reason], [])

        ranked = self.rank(desc_text, req.unit)
        best = ranked[0] if ranked else None
        runner_up = ranked[1].score if len(ranked) > 1 else 0.0
        margin = (best.score - runner_up) if best else 0.0

        if best and best.score >= cfg.accept_score and margin >= cfg.min_margin:
            confidence = min(0.95, best.score * (0.65 + 0.35 * min(1.0, margin / cfg.full_margin)))
            return self._resolve(self._matched_product(best), "description", confidence, req, notes, ranked[:3])

        if not best or best.score < cfg.plausible_score:
            return self._abstain(
                [FLAG_NOT_CARRIED], notes + ["no catalogue product is a plausible match"], ranked[:3]
            )

        tie_break = self._unit_tie_break(req, ranked, notes)
        if tie_break is not None:
            return tie_break

        top = ranked[: cfg.llm_top_k]
        if self.llm is not None:
            llm_result = self._ask_llm(req, top, notes)
            if llm_result is not None:
                return llm_result

        close = [c for c in top if best.score - c.score < cfg.min_margin] or top[:1]
        listing = ", ".join(f"{c.product.part_number} ({c.score:.2f})" for c in close[:3])
        reason = (
            f"several products fit equally well: {listing}"
            if len(close) > 1
            else f"best match {listing} is too weak to accept"
        )
        return self._abstain([FLAG_NEEDS_HUMAN_REVIEW], notes + [reason], top)

    def _unit_tie_break(self, req: LineRequest, ranked: list[Candidate], notes: list[str]) -> MatchResult | None:
        """Close candidates, but the customer named a unit only one of them is sold in
        ("nitrile gloves L - boxes": disposable gloves come in boxes, cut-resistant in
        pairs). That is evidence, not a guess; still capped below the review threshold."""
        cfg = self.config
        unit = normalize_unit(req.unit)
        if not unit or not ranked or ranked[0].score < cfg.accept_score:
            return None
        close = [c for c in ranked if ranked[0].score - c.score < cfg.min_margin]
        fits = [c for c in close if _unit_compatible(unit, c.product)]
        if len(close) < 2 or len(fits) != 1:
            return None
        chosen = fits[0]
        others = ", ".join(f"{c.product.part_number} (sold per {c.product.unit})" for c in close if c is not chosen)
        note = (f"description fits several products; only {chosen.product.part_number} is sold per {unit} "
                f"as the customer asked, unlike {others}")
        confidence = min(cfg.review_threshold - 0.05, chosen.score * 0.85)
        return self._resolve(self._matched_product(chosen), "description", confidence, req, notes + [note], close)

    def _matched_product(self, cand: Candidate) -> Product:
        """The product the evidence pointed at; _resolve maps it to its successor."""
        return self.catalog.by_part[cand.replaced_from] if cand.replaced_from else cand.product

    def _ask_llm(self, req: LineRequest, top: list[Candidate], notes: list[str]) -> MatchResult | None:
        allowed = {c.product.part_number: c for c in top}
        request_text = req.as_written if not req.description else f"{req.as_written} | {req.description}"
        try:
            choice = self.llm.choose(request_text, [c.product for c in top])
        except Exception as exc:  # the fallback is optional; never let it break a quote
            notes.append(f"LLM fallback failed: {type(exc).__name__}")
            return None
        if choice.part_number is None:
            notes.append(f"LLM fallback declined: {choice.reason}")
            return None
        if choice.part_number not in allowed:
            notes.append(f"LLM fallback returned {choice.part_number}, which was not a candidate; ignored")
            return None
        confidence = max(0.0, min(choice.confidence, self.config.llm_max_confidence))
        return self._resolve(
            self._matched_product(allowed[choice.part_number]), "llm", confidence, req,
            notes + [f"LLM chose among {len(top)} retrieved candidates: {choice.reason}"], top,
        )

    def _resolve(
        self,
        product: Product,
        method: str,
        confidence: float,
        req: LineRequest,
        notes: list[str],
        candidates: list[Candidate] | None = None,
        flags: list[str] | None = None,
    ) -> MatchResult:
        """Finish a match: follow discontinued -> replaced_by, check units."""
        flags = list(flags or [])
        notes = list(notes)
        final, chain = self._follow_replacements(product)
        if not final.is_active:
            reason = (
                f"{product.part_number} is discontinued and its replacement chain "
                f"({' -> '.join(chain)}) ends at inactive {final.part_number}"
                if chain
                else f"{product.part_number} is {product.status}; its replacement "
                f"{product.replaced_by} is not in the catalogue"
                if product.replaced_by
                else f"{product.part_number} is {product.status} with no replacement listed"
            )
            return self._abstain(
                [FLAG_NEEDS_HUMAN_REVIEW, FLAG_DISCONTINUED_NO_REPLACEMENT], notes + [reason], candidates or []
            )
        if chain:
            flags.append(FLAG_DISCONTINUED_REPLACED)
            via = f" via {' -> '.join(chain[:-1])}" if len(chain) > 1 else ""
            notes.append(
                f"{product.part_number} is discontinued; substituted replacement "
                f"{final.part_number}{via} ({final.description})"
            )
            confidence -= 0.05

        agreements, conflicts = self._note_specs(req, final)
        for note in agreements:
            if not any(note in n for n in notes):
                notes.append(f"customer note '{note}' agrees with {final.part_number}")
        if conflicts:
            flags.append(FLAG_NOTE_CONFLICT)
            notes.append(f"customer note '{conflicts[0]}' does not agree with {final.part_number} "
                         f"({final.description})")

        req_unit = normalize_unit(req.unit)
        if req_unit and req_unit != final.unit and as_each_for(req_unit, final.unit, final.description):
            notes.append(f"customer unit {req_unit} = 1 {final.unit} of {final.part_number} "
                         f"({final.description}); quantity kept as {_qty(req.quantity)}")
        unit_note = _unit_problem(req, final)
        if unit_note:
            flags.append(FLAG_UNIT_MISMATCH)
            notes.append(unit_note)
        elif method in ("description", "llm"):
            # A part number names the SKU, and so its unit. A description does not:
            # "300" bolts could be 300 pieces or 300 boxes of 100.
            pack_note = _pack_unit_unclear(req, final)
            if pack_note:
                flags.append(FLAG_UNIT_UNCLEAR)
                notes.append(pack_note)

        return self._finish(MatchResult(
            ridgeline_part_number=final.part_number,
            match_method=method,
            confidence=confidence,
            needs_review=False,
            flags=flags,
            notes=notes,
            candidates=candidates or [],
        ))

    def _note_specs(self, req: LineRequest, product: Product) -> tuple[list[str], list[str]]:
        """Customer notes whose size/grade specs all appear in the product (agree)
        or include one that does not (conflict). Notes without specs are ignored."""
        agree, conflict = [], []
        product_tokens = self._product_tokens.get(product.part_number, set())
        product_pack = _pack_size(product.description)
        for note in req.notes:
            pack = _pack_size(note)
            if pack is not None and product_pack is not None:
                (agree if pack == product_pack else conflict).append(note)
                continue
            specs = [t for t in tokens(note) if is_spec_token(t)]
            if not specs:
                continue
            (agree if all(t in product_tokens for t in specs) else conflict).append(note)
        return agree, conflict

    def _abstain(self, flags: list[str], notes: list[str], candidates: list[Candidate]) -> MatchResult:
        return self._finish(MatchResult(
            ridgeline_part_number=None,
            match_method=None,
            confidence=0.0,
            needs_review=True,
            flags=flags,
            notes=notes,
            candidates=candidates,
        ))

    def _finish(self, r: MatchResult) -> MatchResult:
        """The one place the decision fields are made consistent."""
        r.flags = list(dict.fromkeys(r.flags))
        if r.ridgeline_part_number is None:
            r.match_method = None
            r.confidence = 0.0
            if not set(r.flags) & {FLAG_NEEDS_HUMAN_REVIEW, FLAG_NOT_CARRIED}:
                r.flags.insert(0, FLAG_NEEDS_HUMAN_REVIEW)
        else:
            # Decide on the value we report (2 dp): 0.95 - 0.05 is 0.8999..., which
            # must not be "below 0.90" while the output says 0.9.
            r.confidence = round(max(0.0, min(1.0, r.confidence)), 2)
            if r.confidence < self.config.review_threshold:
                r.flags.append(FLAG_LOW_CONFIDENCE)
        r.needs_review = r.ridgeline_part_number is None or bool(set(r.flags) & REVIEW_FLAGS)
        return r

    def _follow_replacements(self, product: Product) -> tuple[Product, list[str]]:
        """Walk replaced_by from a non-active product. Returns (final, successors)."""
        chain: list[str] = []
        current = product
        while not current.is_active and current.replaced_by and current.replaced_by not in chain:
            nxt = self.catalog.by_part.get(current.replaced_by)
            if nxt is None:
                break
            chain.append(nxt.part_number)
            current = nxt
        return current, chain


_PACK_SIZE_RE = re.compile(r"\b(?:cs|case|bx|box|pk|pack|pkg)\s*(?:of\s*)?(\d+)\b", re.IGNORECASE)


def _pack_size(text: str) -> int | None:
    """'case of 12' / 'cs of 12' / 'box of 100' -> 12 / 12 / 100."""
    m = _PACK_SIZE_RE.search(text)
    return int(m.group(1)) if m else None


def _qty(q) -> str:
    return "unknown" if q is None else f"{q:g}"


def _unit_compatible(unit: str, product: Product) -> bool:
    return compatible(unit, product.unit, product.description)


PACK_UNITS = {"BX": "box", "CS": "case", "PK": "pack"}


def _pack_unit_unclear(req: LineRequest, product: Product) -> str | None:
    if req.unit or req.quantity is None or product.unit not in PACK_UNITS:
        return None
    m = re.search(r"\b(?:box|case|pack)\s+of\s+(\d+)", product.description, re.IGNORECASE)
    size = int(m.group(1)) if m else None
    hint = ""
    if size and req.quantity >= size and float(req.quantity) % size == 0:
        hint = f"; if that is {req.quantity:g} pieces, quote {int(req.quantity // size)} {product.unit}"
    return (f"quantity {req.quantity:g} has no unit and {product.part_number} is sold per "
            f"{PACK_UNITS[product.unit]}{f' of {size}' if size else ''}{hint}")


def _unit_problem(req: LineRequest, product: Product) -> str | None:
    unit = normalize_unit(req.unit)
    if not unit or _unit_compatible(unit, product):
        return None
    qty = "" if req.quantity is None else f"{req.quantity:g} "
    return f"requested {qty}{unit}; {product.part_number} is sold per {product.unit} ({product.description})"
