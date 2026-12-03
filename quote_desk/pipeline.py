"""RFQ file -> output JSON: extract lines, resolve the customer, match each line.

    python -m quote_desk.pipeline                 # every RFQ in the data pack -> outputs/
    python -m quote_desk.pipeline path/to/rfq.pdf # one file
    python -m quote_desk.pipeline --no-llm        # fully deterministic: no LLM fallback
    python -m quote_desk.pipeline --ocr           # also transcribe handwritten photos (needs LLM_API_KEY)

Photos are stubbed by default (one line, flag "stub", needs_review) because reading
them requires OCR.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import DEFAULT_DATA_DIR, Catalog
from .config import PROJECT_ROOT
from .customers import CustomerResolver
from .extraction import REVIEW_FLAGS as EXTRACTION_REVIEW_FLAGS
from .extraction import ExtractedRFQ, Transcriber, extract
from .matcher import FLAG_UNIT_MISMATCH, FLAG_UNIT_UNCLEAR, LineRequest, MatchConfig, Matcher
from .units import normalize_unit

RFQ_SUFFIXES = {".txt", ".eml", ".pdf", ".xlsx", ".xlsm", ".png", ".jpg", ".jpeg"}


class Pipeline:
    def __init__(self, matcher: Matcher, resolver: CustomerResolver, transcriber: Transcriber | None = None):
        self.matcher = matcher
        self.resolver = resolver
        self.transcriber = transcriber

    @classmethod
    def from_data_dir(cls, data_dir: Path | str = DEFAULT_DATA_DIR, use_llm: bool = True,
                      ocr: bool = False, config: MatchConfig | None = None) -> "Pipeline":
        llm = transcriber = None
        if use_llm:
            from .llm import chooser_from_env

            llm = chooser_from_env()
        if ocr:
            from .llm import transcriber_from_env

            transcriber = transcriber_from_env()
            if transcriber is None:
                raise SystemExit("--ocr needs an OpenAI key in LLM_API_KEY")
        return cls(Matcher(Catalog.load(data_dir), llm=llm, config=config), CustomerResolver.load(data_dir), transcriber)

    def process(self, path: Path | str) -> dict:
        rfq = extract(path, self.matcher.vocabulary, self.transcriber)
        customer = self.resolver.resolve(rfq.text, rfq.sender)
        out = {
            "rfq_id": rfq.rfq_id,
            "customer_id": customer.customer_id,
            "customer_name": customer.customer_name,
            "lines": self._lines(rfq),
            "non_item_rows": rfq.non_item_rows,
        }
        out["_customer"] = {  # kept for logs/evaluation; stripped before writing
            "method": customer.method, "confidence": round(customer.confidence, 2),
            "needs_review": customer.needs_review, "flags": customer.flags, "note": customer.note,
        }
        return out

    def _lines(self, rfq: ExtractedRFQ) -> list[dict]:
        if rfq.stub_reason:
            return [{
                "line": 1,
                "as_written": "handwritten RFQ photo (not transcribed)",
                "quantity": None, "unit": None, "ridgeline_part_number": None,
                "match_method": None, "confidence": 0.0, "needs_review": True,
                "flags": ["stub", "needs_human_review"], "note": rfq.stub_reason,
            }]
        lines = []
        for n, ex in enumerate(rfq.lines, start=1):
            result = self.matcher.match(LineRequest(
                as_written=ex.as_written, part_number=ex.part_number, description=ex.description,
                quantity=ex.quantity, unit=ex.unit, notes=ex.customer_notes,
            ))
            product = self.matcher.catalog.by_part.get(result.ridgeline_part_number or "")
            # Quote in Ridgeline's selling unit when the customer's unit agrees with it
            # (or is implied by a part number); otherwise keep the customer's unit.
            unit_doubt = {FLAG_UNIT_MISMATCH, FLAG_UNIT_UNCLEAR} & set(result.flags)
            unit = product.unit if product and not unit_doubt else normalize_unit(ex.unit)
            if ex.quantity is None and ex.unit is None:
                unit = None  # nothing stated: a unit here would be our assumption, not the customer's
            flags = list(dict.fromkeys(ex.flags + result.flags))
            notes = [f"customer note: {n}" for n in ex.customer_notes] + ex.notes + result.notes
            line = {
                "line": n,
                "as_written": ex.as_written,
                "quantity": ex.quantity,
                "unit": unit,
                "ridgeline_part_number": result.ridgeline_part_number,
                "match_method": result.match_method,
                "confidence": round(result.confidence, 2),
                "needs_review": result.needs_review or bool(set(ex.flags) & EXTRACTION_REVIEW_FLAGS),
                "flags": flags,
            }
            if notes:
                line["note"] = "; ".join(notes)
            lines.append(line)
        return lines


def write_output(result: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['rfq_id']}.json"
    public = {k: v for k, v in result.items() if not k.startswith("_")}
    path.write_text(json.dumps(public, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="RFQ files (default: every RFQ in the data pack)")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--no-llm", action="store_true", help="deterministic only: no LLM matching fallback")
    ap.add_argument("--ocr", action="store_true", help="transcribe handwritten photos instead of stubbing them")
    ap.add_argument("--extract-only", action="store_true", help="print the extracted lines as JSON and stop")
    args = ap.parse_args(argv)

    files = args.files or sorted(p for p in (args.data / "rfqs").iterdir() if p.suffix.lower() in RFQ_SUFFIXES)
    pipeline = Pipeline.from_data_dir(args.data, use_llm=not args.no_llm, ocr=args.ocr)
    if args.extract_only:
        for f in files:
            rfq = extract(f, pipeline.matcher.vocabulary, pipeline.transcriber)
            print(json.dumps({"rfq_id": rfq.rfq_id, "source_type": rfq.source_type,
                              "lines": [ln.to_dict() for ln in rfq.lines],
                              "non_item_rows": rfq.non_item_rows, "stub_reason": rfq.stub_reason},
                             indent=2, ensure_ascii=False))
        return 0
    mode = "deterministic" if pipeline.matcher.llm is None else "with LLM fallback"
    print(f"Processing {len(files)} RFQ(s), {mode}")
    for f in files:
        result = pipeline.process(f)
        path = write_output(result, args.out)
        lines = result["lines"]
        matched = sum(1 for ln in lines if ln["ridgeline_part_number"])
        review = sum(1 for ln in lines if ln["needs_review"])
        cust = result["customer_id"] or "unknown customer"
        print(f"  {f.name:30} {cust:16} {len(lines):2} lines, {matched} matched, {review} for review -> {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
