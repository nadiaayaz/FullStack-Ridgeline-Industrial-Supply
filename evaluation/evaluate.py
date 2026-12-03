"""Score the quote desk pipeline against the answer keys for RFQ 01-03.

This is the only module that reads ``answer_key/``. The pipeline package never
imports it, and ``tests/test_evaluation.py`` checks that ``quote_desk/`` does not
mention the answer key at all.

    .venv/bin/python -m evaluation.evaluate             # run the pipeline per threshold, score, write results.json
    .venv/bin/python -m evaluation.evaluate --no-llm        # deterministic matching only

Lines are aligned by line number. The pipeline is run once per candidate review
threshold (0.70, 0.80, 0.90) with ``MatchConfig(review_threshold=t)``, so every
number below is measured, not simulated. A match is *auto-accepted* when it has a
part number and needs_review is false; that is what the threshold controls.

extraction_accuracy   lines with the right quantity and unit / (expected lines + spurious lines)
match_precision       correct auto-accepted part numbers / auto-accepted part numbers
match_recall          correct auto-accepted part numbers / lines whose expected part is not null
suggestion_precision  correct part numbers / all part numbers proposed (reviewed or not)
suggestion_recall     correct part numbers / lines whose expected part is not null
customer_id_accuracy  RFQs with the right customer_id / RFQs
abstention_accuracy   lines where (predicted is null) == (expected is null) / lines
false_match_rate      lines given a wrong non-null part number (including lines that should
                      have abstained) / lines
false_auto_accept_rate  false matches that skipped review / lines
review_rate           lines with needs_review true / predicted lines

Threshold selection: the highest candidate whose match_precision is 1.0. If none
reaches it, nothing is selected, the false positives are listed and the command
exits non-zero: the fix belongs in the matcher, not in the threshold.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from quote_desk.catalog import DEFAULT_DATA_DIR
from quote_desk.matcher import MatchConfig

ROOT = Path(__file__).resolve().parent.parent
ANSWER_KEY_DIR = DEFAULT_DATA_DIR / "answer_key"
RFQ_DIR = DEFAULT_DATA_DIR / "rfqs"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"
EVALUATED = ("rfq_01_email.txt", "rfq_02_clearwater.pdf", "rfq_03_tricounty.xlsx")
THRESHOLDS = (0.70, 0.80, 0.90)
REQUIRED_PRECISION = 1.0


@dataclass
class LineScore:
    rfq_id: str
    line: int
    expected: dict | None
    predicted: dict | None

    # ---- extraction
    @property
    def quantity_ok(self) -> bool:
        return bool(self.expected and self.predicted) and _same_qty(
            self.expected["quantity"], self.predicted["quantity"])

    @property
    def unit_ok(self) -> bool:
        return bool(self.expected and self.predicted) and self.expected["unit"] == self.predicted["unit"]

    @property
    def extraction_ok(self) -> bool:
        return self.quantity_ok and self.unit_ok

    # ---- matching
    @property
    def expected_part(self) -> str | None:
        return self.expected["expected_part_number"] if self.expected else None

    @property
    def predicted_part(self) -> str | None:
        return self.predicted["ridgeline_part_number"] if self.predicted else None

    @property
    def match_ok(self) -> bool:
        return self.predicted_part is not None and self.predicted_part == self.expected_part

    @property
    def false_match(self) -> bool:
        return self.predicted_part is not None and self.predicted_part != self.expected_part

    @property
    def auto_accepted(self) -> bool:
        return self.predicted_part is not None and not self.needs_review

    @property
    def abstention_ok(self) -> bool:
        return bool(self.expected and self.predicted) and (
            (self.predicted_part is None) == (self.expected_part is None))

    @property
    def method_ok(self) -> bool:
        return bool(self.expected and self.predicted) and (
            self.expected["match_method"] == self.predicted["match_method"])

    @property
    def flags_ok(self) -> bool:
        return bool(self.expected and self.predicted) and (
            set(self.expected["flags"]) == set(self.predicted["flags"]))

    @property
    def expected_flags_found(self) -> bool:
        return bool(self.expected and self.predicted) and (
            set(self.expected["flags"]) <= set(self.predicted["flags"]))

    @property
    def needs_review(self) -> bool:
        return bool(self.predicted and self.predicted["needs_review"])

    @property
    def confidence(self) -> float:
        return float(self.predicted["confidence"]) if self.predicted else 0.0

    def detail(self) -> dict:
        p, e = self.predicted or {}, self.expected or {}
        problems = [name for name, ok in (
            ("missing_line", bool(p)), ("spurious_line", bool(e)),
            ("quantity", self.quantity_ok or not (p and e)), ("unit", self.unit_ok or not (p and e)),
            ("part_number", self.match_ok or (p and e and self.expected_part is None and self.predicted_part is None)),
            ("match_method", self.method_ok or not (p and e)), ("flags", self.flags_ok or not (p and e)),
        ) if not ok]
        return {
            "rfq_id": self.rfq_id, "line": self.line,
            "as_written": p.get("as_written", e.get("as_written")),
            "expected": {k: e.get(k) for k in ("quantity", "unit", "expected_part_number", "match_method", "flags")}
            if e else None,
            "predicted": {k: p.get(k) for k in ("quantity", "unit", "ridgeline_part_number", "match_method",
                                                 "confidence", "needs_review", "flags")} if p else None,
            "correct": not problems, "problems": problems,
        }


@dataclass
class RFQScore:
    rfq_id: str
    expected: dict
    predicted: dict
    lines: list[LineScore] = field(default_factory=list)

    @property
    def customer_ok(self) -> bool:
        return self.expected["customer_id"] == self.predicted["customer_id"]

    @property
    def non_item_rows_ok(self) -> bool | None:
        """None when the answer key does not grade non-item rows for this RFQ."""
        if "non_item_rows" not in self.expected:
            return None
        want = [_strip_annotation(r) for r in self.expected["non_item_rows"]]
        got = [_strip_annotation(r) for r in self.predicted.get("non_item_rows") or []]
        return want == got


def align(rfq_id: str, expected: dict, predicted: dict) -> RFQScore:
    exp = {l["line"]: l for l in expected["lines"]}
    pred = {l["line"]: l for l in predicted["lines"]}
    score = RFQScore(rfq_id, expected, predicted)
    for n in sorted(exp.keys() | pred.keys()):
        score.lines.append(LineScore(rfq_id, n, exp.get(n), pred.get(n)))
    return score


def metrics(rfqs: list[RFQScore]) -> dict:
    """Headline metrics for predictions made at one review threshold."""
    lines = [l for r in rfqs for l in r.lines]
    expected = [l for l in lines if l.expected]
    predicted = [l for l in lines if l.predicted]
    proposed = [l for l in lines if l.predicted_part is not None]
    accepted = [l for l in proposed if l.auto_accepted]
    should_match = [l for l in lines if l.expected_part is not None]
    return {
        "extraction_accuracy": _ratio(sum(l.extraction_ok for l in lines), len(lines)),
        "match_precision": _ratio(sum(l.match_ok for l in accepted), len(accepted)),
        "match_recall": _ratio(sum(l.match_ok and l.auto_accepted for l in should_match), len(should_match)),
        "suggestion_precision": _ratio(sum(l.match_ok for l in proposed), len(proposed)),
        "suggestion_recall": _ratio(sum(l.match_ok for l in should_match), len(should_match)),
        "customer_id_accuracy": _ratio(sum(r.customer_ok for r in rfqs), len(rfqs)),
        "abstention_accuracy": _ratio(sum(l.abstention_ok for l in expected), len(lines)),
        "false_match_rate": _ratio(sum(l.false_match for l in lines), len(lines)),
        "false_auto_accept_rate": _ratio(sum(l.false_match and l.auto_accepted for l in lines), len(lines)),
        "review_rate": _ratio(sum(l.needs_review for l in predicted), len(predicted)),
    }


def score(predictions: dict[str, dict], answer_dir: Path = ANSWER_KEY_DIR) -> list[RFQScore]:
    """``predictions`` maps rfq_id to the pipeline's output dict."""
    return [align(rfq_id, _load_answer(answer_dir, rfq_id), pred) for rfq_id, pred in predictions.items()]


def compare_thresholds(runs: dict[float, list[RFQScore]]) -> list[dict]:
    rows = []
    for t, rfqs in sorted(runs.items()):
        lines = [l for r in rfqs for l in r.lines]
        m = metrics(rfqs)
        rows.append({
            "threshold": t,
            "match_precision": m["match_precision"],
            "match_recall": m["match_recall"],
            "review_rate": m["review_rate"],
            "false_auto_accept_rate": m["false_auto_accept_rate"],
            "auto_accepted": sum(l.auto_accepted for l in lines),
            "sent_to_review": sum(l.needs_review for l in lines),
            "false_positives": [_fp(l) for l in lines if l.false_match and l.auto_accepted],
        })
    return rows


def select_threshold(rows: list[dict], required: float = REQUIRED_PRECISION) -> float | None:
    """Highest threshold that keeps auto-accepted precision at ``required``."""
    ok = [r["threshold"] for r in rows if r["match_precision"] >= required]
    return max(ok) if ok else None


def evaluate(runs: dict[float, list[RFQScore]]) -> dict:
    """``runs`` maps each candidate threshold to the scored pipeline run made with it."""
    comparison = compare_thresholds(runs)
    chosen = select_threshold(comparison)
    rfqs = runs[chosen if chosen is not None else max(runs)]
    lines = [l for r in rfqs for l in r.lines]
    both = [l for l in lines if l.expected and l.predicted]
    head = metrics(rfqs)
    correct = [l.confidence for l in lines if l.match_ok]
    wrong = [l.confidence for l in lines if l.false_match]
    abstain_exp = [l for l in both if l.expected_part is None]
    graded = [r for r in rfqs if r.non_item_rows_ok is not None]
    return {
        "threshold": chosen,
        "extraction_accuracy": head["extraction_accuracy"],
        "match_precision": head["match_precision"],
        "match_recall": head["match_recall"],
        "threshold_selection": {
            "candidates": list(THRESHOLDS),
            "rule": f"highest candidate with auto-accepted match_precision >= {REQUIRED_PRECISION}",
            "selected": chosen,
            "comparison": comparison,
        },
        "additional_metrics": {
            "customer_id_accuracy": head["customer_id_accuracy"],
            "abstention_accuracy": head["abstention_accuracy"],
            "false_match_rate": head["false_match_rate"],
            "review_rate": head["review_rate"],
            "false_auto_accept_rate": head["false_auto_accept_rate"],
            "suggestion_precision": head["suggestion_precision"],
            "suggestion_recall": head["suggestion_recall"],
            "quantity_accuracy": _ratio(sum(l.quantity_ok for l in lines), len(lines)),
            "unit_accuracy": _ratio(sum(l.unit_ok for l in lines), len(lines)),
            "line_count_accuracy": _ratio(sum(len(r.expected["lines"]) == len(r.predicted["lines"]) for r in rfqs),
                                          len(rfqs)),
            "match_method_accuracy": _ratio(sum(l.method_ok for l in both), len(lines)),
            "flag_exact_match_rate": _ratio(sum(l.flags_ok for l in both), len(lines)),
            "expected_flags_found_rate": _ratio(sum(l.expected_flags_found for l in both), len(lines)),
            "abstention_recall": _ratio(sum(l.predicted_part is None for l in abstain_exp), len(abstain_exp)),
            "non_item_rows_accuracy": _ratio(sum(bool(r.non_item_rows_ok) for r in graded),
                                             len(graded)),
            "mean_confidence_correct": _mean(correct),
            "min_confidence_correct": min(correct) if correct else None,
            "mean_confidence_false_match": _mean(wrong),
        },
        "counts": {
            "rfqs": len(rfqs),
            "expected_lines": sum(bool(l.expected) for l in lines),
            "predicted_lines": sum(bool(l.predicted) for l in lines),
            "expected_matches": sum(l.expected_part is not None for l in lines),
            "proposed_matches": sum(l.predicted_part is not None for l in lines),
            "correct_matches": sum(l.match_ok for l in lines),
            "auto_accepted_matches": sum(l.auto_accepted for l in lines),
            "false_matches": sum(l.false_match for l in lines),
            "expected_abstentions": sum(l.expected_part is None for l in lines if l.expected),
            "lines_sent_to_review": sum(l.needs_review for l in lines),
        },
        "per_rfq": [
            {"rfq_id": r.rfq_id,
             "customer_id": {"expected": r.expected["customer_id"], "predicted": r.predicted["customer_id"],
                             "correct": r.customer_ok},
             "non_item_rows_correct": r.non_item_rows_ok,
             **{k: v for k, v in metrics([r]).items() if k != "customer_id_accuracy"}}
            for r in rfqs
        ],
        "lines": [l.detail() for l in lines],
        "definitions": {
            "threshold": "Review threshold selected from the candidates: a match below this confidence "
                         "gets needs_review. Headline metrics are measured on the pipeline run at this value.",
            "auto_accepted": "A line with a part number and needs_review false.",
            "extraction_accuracy": "Lines with correct quantity and unit / (expected lines + spurious lines).",
            "match_precision": "Correct auto-accepted part numbers / auto-accepted part numbers.",
            "match_recall": "Correct auto-accepted part numbers / lines whose expected part number is not null.",
            "suggestion_precision": "Correct part numbers / all non-null part numbers proposed, reviewed or not.",
            "suggestion_recall": "Correct part numbers / lines whose expected part number is not null.",
            "customer_id_accuracy": "RFQs with the correct customer_id / RFQs.",
            "abstention_accuracy": "Lines where predicted-null agrees with expected-null / lines.",
            "false_match_rate": "Lines given a wrong non-null part number (incl. should-abstain lines) / lines.",
            "false_auto_accept_rate": "False matches that were NOT sent to review / lines.",
            "review_rate": "Lines with needs_review true / predicted lines.",
            "non_item_rows_accuracy": "Only RFQs whose answer key has non_item_rows are graded (rfq_03); "
                                      "compared after dropping trailing parenthetical annotations.",
        },
    }


def run_pipeline(use_llm: bool, review_threshold: float) -> dict[str, dict]:
    from quote_desk.pipeline import Pipeline

    pipe = Pipeline.from_data_dir(use_llm=use_llm, config=MatchConfig(review_threshold=review_threshold))
    out = {}
    for name in EVALUATED:
        result = pipe.process(RFQ_DIR / name)
        result.pop("_customer", None)
        out[result["rfq_id"]] = result
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-llm", action="store_true", help="run the pipeline without the LLM fallback")
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    args = ap.parse_args(argv)

    runs = {t: score(run_pipeline(not args.no_llm, t)) for t in THRESHOLDS}
    results = evaluate(runs)
    results["source"] = "pipeline run per threshold" + (" (no LLM)" if args.no_llm else "")
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")

    print(f"Evaluated {results['counts']['rfqs']} RFQs, {results['counts']['expected_lines']} lines "
          f"({results['source']})\n")
    print(f"  {'threshold':>9} {'precision':>9} {'recall':>7} {'review':>7} {'auto':>5} {'false+':>6}")
    for row in results["threshold_selection"]["comparison"]:
        print(f"  {row['threshold']:>9.2f} {row['match_precision']:>9.3f} {row['match_recall']:>7.3f} "
              f"{row['review_rate']:>7.3f} {row['auto_accepted']:>5} {len(row['false_positives']):>6}")
    chosen = results["threshold"]
    if chosen is None:
        print("\nNo threshold keeps match precision at 1.0. Auto-accepted false positives:")
        for row in results["threshold_selection"]["comparison"]:
            for fp in row["false_positives"]:
                print(f"  @{row['threshold']:.2f} {fp}")
    else:
        print(f"\nSelected threshold {chosen:.2f}")
    for k in ("extraction_accuracy", "match_precision", "match_recall"):
        print(f"  {k:24} {results[k]:.3f}")
    for k in ("customer_id_accuracy", "abstention_accuracy", "false_match_rate", "review_rate"):
        print(f"  {k:24} {results['additional_metrics'][k]:.3f}")
    for line in results["lines"]:
        if not line["correct"]:
            print(f"  ! {line['rfq_id']} line {line['line']}: {', '.join(line['problems'])}")
    print(f"Wrote {args.results.relative_to(ROOT) if args.results.is_relative_to(ROOT) else args.results}")
    return 0 if chosen is not None else 1


# ---------------------------------------------------------------- helpers

def _load_answer(answer_dir: Path, rfq_id: str) -> dict:
    return json.loads((answer_dir / f"{rfq_id}.json").read_text())


def _fp(line: LineScore) -> dict:
    p = line.predicted or {}
    return {"rfq_id": line.rfq_id, "line": line.line, "as_written": p.get("as_written"),
            "predicted": line.predicted_part, "expected": line.expected_part,
            "match_method": p.get("match_method"), "confidence": p.get("confidence")}


def _same_qty(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return float(a) == float(b)


def _strip_annotation(row: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", row).strip()


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


if __name__ == "__main__":
    raise SystemExit(main())
