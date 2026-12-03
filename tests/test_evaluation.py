"""Evaluation metric tests on hand-made data, plus the answer-key isolation rule."""

import unittest
from pathlib import Path

from evaluation.evaluate import align, compare_thresholds, metrics, select_threshold

ROOT = Path(__file__).resolve().parent.parent


def exp(line, part, qty=1, unit="EA", flags=()):
    return {"line": line, "as_written": f"item {line}", "quantity": qty, "unit": unit,
            "expected_part_number": part, "match_method": "description" if part else None, "flags": list(flags)}


def pred(line, part, qty=1, unit="EA", conf=0.9, review=False, flags=()):
    return {"line": line, "as_written": f"item {line}", "quantity": qty, "unit": unit,
            "ridgeline_part_number": part, "match_method": "description" if part else None,
            "confidence": conf if part else 0.0, "needs_review": review or part is None, "flags": list(flags)}


def rfq(lines, customer="C1"):
    return {"rfq_id": "r", "customer_id": customer, "lines": lines}


class MetricTests(unittest.TestCase):
    def setUp(self):
        expected = rfq([exp(1, "A"), exp(2, "B"), exp(3, None), exp(4, "D", qty=2, unit="BX")])
        predicted = rfq([pred(1, "A"), pred(2, "X", conf=0.6, review=True), pred(3, "C"),
                         pred(4, None, qty=3, unit="BX")], customer="C2")
        self.m = metrics([align("r", expected, predicted)])

    def test_auto_accepted_matching(self):
        # Auto-accepted: A (right) and C (wrong); X went to review.
        self.assertEqual(self.m["match_precision"], 0.5)
        self.assertEqual(self.m["match_recall"], round(1 / 3, 4))     # of A, B, D only A
        self.assertEqual(self.m["false_auto_accept_rate"], 0.25)      # C, out of 4 lines

    def test_suggestions_include_reviewed_lines(self):
        self.assertEqual(self.m["suggestion_precision"], round(1 / 3, 4))  # A right; X, C wrong
        self.assertEqual(self.m["suggestion_recall"], round(1 / 3, 4))
        self.assertEqual(self.m["false_match_rate"], 0.5)                  # X and C

    def test_abstention_and_review(self):
        self.assertEqual(self.m["abstention_accuracy"], 0.5)  # lines 1, 2 agree; 3 and 4 do not
        self.assertEqual(self.m["review_rate"], 0.5)          # line 2 (low conf) and line 4 (abstained)

    def test_extraction_and_customer(self):
        self.assertEqual(self.m["extraction_accuracy"], 0.75)  # line 4 quantity wrong
        self.assertEqual(self.m["customer_id_accuracy"], 0.0)

    def test_missing_and_spurious_lines_count_against_extraction(self):
        m = metrics([align("r", rfq([exp(1, "A"), exp(2, "B")]), rfq([pred(1, "A"), pred(3, "Z")]))])
        self.assertEqual(m["extraction_accuracy"], round(1 / 3, 4))
        self.assertEqual(m["match_recall"], 0.5)
        self.assertEqual(m["match_precision"], 0.5)


class ThresholdSelectionTests(unittest.TestCase):
    def _runs(self, review_at_90_for_wrong: bool):
        e = rfq([exp(1, "A"), exp(2, "B")])
        lo = [align("r", e, rfq([pred(1, "A", conf=0.95), pred(2, "X", conf=0.85)]))]
        hi = [align("r", e, rfq([pred(1, "A", conf=0.95),
                                 pred(2, "X", conf=0.85, review=review_at_90_for_wrong)]))]
        return compare_thresholds({0.7: lo, 0.8: lo, 0.9: hi})

    def test_highest_threshold_with_full_precision_is_chosen(self):
        rows = self._runs(review_at_90_for_wrong=True)
        self.assertEqual([r["match_precision"] for r in rows], [0.5, 0.5, 1.0])
        self.assertEqual(select_threshold(rows), 0.9)

    def test_nothing_selected_and_false_positives_listed_when_precision_never_reaches_one(self):
        rows = self._runs(review_at_90_for_wrong=False)
        self.assertIsNone(select_threshold(rows))
        self.assertEqual(rows[-1]["false_positives"][0]["predicted"], "X")


class IsolationTests(unittest.TestCase):
    def test_pipeline_package_never_mentions_the_answer_key(self):
        for path in (ROOT / "quote_desk").rglob("*.py"):
            self.assertNotIn("answer_key", path.read_text(), path)


if __name__ == "__main__":
    unittest.main()
