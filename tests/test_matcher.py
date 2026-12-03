"""Matcher tests. Cases are written out by hand; the answer key is never read here."""

import unittest

from quote_desk.catalog import Catalog
from quote_desk.matcher import LLMChoice, LineRequest, MatchConfig, Matcher, MatchResult
from quote_desk.text import tokens

CATALOG = Catalog.load()


class FakeLLM:
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.calls = answer, error, []

    def choose(self, request_text, candidates):
        self.calls.append((request_text, [p.part_number for p in candidates]))
        if self.error:
            raise self.error
        return self.answer(candidates) if callable(self.answer) else self.answer


class TokenizerTests(unittest.TestCase):
    def test_bolt_spec_matches_catalogue_wording(self):
        rfq = set(tokens('1/2-13 x 2" grade 8 hex bolts'))
        cat = set(tokens("Hex cap screw 1/2-13 x 2 in, grade 8, yellow zinc, box of 100"))
        self.assertTrue({"1/2-13", "1/2in", "2in", "grade8", "hex", "screw"} <= rfq & cat)

    def test_mixed_numbers_and_abbreviations(self):
        self.assertIn("1-1/2in", tokens("bolts 3/8 x 1 1/2 gr5"))
        self.assertIn("grade5", tokens("bolts 3/8 x 1 1/2 gr5"))
        self.assertEqual(tokens('2" flange gaskets 150#'), ["2in", "flange", "gasket", "150lb"])
        self.assertIn("214", tokens("O-ring AS568-214, Buna-N 70A"))


class PriorityTests(unittest.TestCase):
    def setUp(self):
        self.m = Matcher(CATALOG)

    def test_exact_ridgeline_part_number(self):
        r = self.m.match(LineRequest("RL159429 x 3", quantity=3))
        self.assertEqual((r.ridgeline_part_number, r.match_method), ("RL159429", "ridgeline_part_number"))
        self.assertFalse(r.needs_review)

    def test_unknown_ridgeline_number_falls_through_to_description(self):
        r = self.m.match(LineRequest("RL999999 6204-2RS bearing"))
        self.assertEqual((r.ridgeline_part_number, r.match_method), ("RL171482", "description"))
        self.assertIn("RL999999 is not in the Ridgeline catalogue", r.note)

    def test_part_number_beats_description(self):
        # The text describes a different bearing; the explicit part number wins.
        r = self.m.match(LineRequest("RL171482 6205-ZZ bearing"))
        self.assertEqual(r.ridgeline_part_number, "RL171482")

    def test_cross_reference(self):
        r = self.m.match(LineRequest("APX-BB-6206ZZ", "APX-BB-6206ZZ", "Ball bearing 6206 ZZ shielded", 12, "EA"))
        self.assertEqual((r.ridgeline_part_number, r.match_method), ("RL178907", "cross_reference"))
        self.assertEqual(r.flags, [])

    def test_cross_reference_found_in_free_text(self):
        r = self.m.match(LineRequest("NF-220418 3/4 brass ball valve FP", quantity=15))
        self.assertEqual((r.ridgeline_part_number, r.match_method), ("RL134741", "cross_reference"))

    def test_discontinued_cross_reference_is_replaced(self):
        r = self.m.match(LineRequest("APX-HF-JIC08-90", "APX-HF-JIC08-90", "JIC -08 x 1/2 NPT 90 elbow", 25, "EA"))
        self.assertEqual((r.ridgeline_part_number, r.match_method), ("RL120374", "cross_reference"))
        self.assertEqual(r.flags, ["discontinued_replaced"])
        self.assertIn("RL150432 is discontinued", r.note)

    def test_discontinued_ridgeline_number_is_replaced(self):
        r = self.m.match(LineRequest("RL150432 x 5"))
        self.assertEqual((r.ridgeline_part_number, r.match_method), ("RL120374", "ridgeline_part_number"))
        self.assertIn("discontinued_replaced", r.flags)

    def test_ambiguous_cross_reference_abstains_without_description(self):
        r = self.m.match(LineRequest("NF-610338", "NF-610338"))
        self.assertIsNone(r.ridgeline_part_number)
        self.assertIn("ambiguous_cross_reference", r.flags)
        self.assertTrue(r.needs_review)

    def test_ambiguous_cross_reference_resolved_by_description(self):
        r = self.m.match(LineRequest("NF-610338", "NF-610338", "push to connect elbow 3/8"))
        self.assertEqual(r.ridgeline_part_number, "RL177128")
        self.assertTrue(r.needs_review)  # the sheet itself says "dup? Maria to confirm"

    def test_cross_reference_conflicting_with_description_is_flagged(self):
        r = self.m.match(LineRequest("NF-220418", "NF-220418", "2 in 316 stainless ball valve full port"))
        self.assertEqual(r.ridgeline_part_number, "RL134741")
        self.assertIn("cross_reference_conflict", r.flags)
        self.assertTrue(r.needs_review)

    def test_unknown_competitor_part_matched_by_description(self):
        r = self.m.match(LineRequest("APX-FL-HE10", "APX-FL-HE10", "Hyd. return element 10 micron cellulose", 6, "EA"))
        self.assertEqual((r.ridgeline_part_number, r.match_method), ("RL194646", "description"))
        # Only the review gate may add a flag here (0.88 sits below the 0.90 threshold).
        expected = ["low_confidence"] if r.confidence < MatchConfig().review_threshold else []
        self.assertEqual(r.flags, expected)

    def test_description_matches(self):
        for text, expected in [
            ("20 ea 6204-2RS bearings", "RL171482"),
            ("10 A42 v-belts", "RL112676"),
            ('1/2-13 x 2" grade 8 hex bolts, 2 boxes', "RL165435"),
            ('1/2" brass ball valve FP', "RL172063"),
            ("5 HP TEFC motor, 1800 rpm, 3 phase", "RL110322"),
            ("o-rings 214 buna", "RL165909"),
        ]:
            with self.subTest(text=text):
                r = self.m.match(LineRequest(text))
                self.assertEqual((r.ridgeline_part_number, r.match_method), (expected, "description"))


class AbstainTests(unittest.TestCase):
    def setUp(self):
        self.m = Matcher(CATALOG)

    def test_previous_order_reference(self):
        r = self.m.match(LineRequest("Same grease cartridges as last order, 2 cases", quantity=2, unit="CS"))
        self.assertIsNone(r.ridgeline_part_number)
        self.assertEqual(r.flags, ["needs_human_review"])

    def test_unresolved_same_as_above(self):
        r = self.m.match(LineRequest('same as above but 1/2"'))
        self.assertIsNone(r.ridgeline_part_number)
        self.assertTrue(r.needs_review)

    def test_resolved_same_as_above_is_matched(self):
        r = self.m.match(LineRequest('same as above but 1/2"', description='1/2" brass ball valve FP'))
        self.assertEqual(r.ridgeline_part_number, "RL172063")

    def test_underspecified_description_abstains(self):
        r = self.m.match(LineRequest("6204 bearing"))  # 2RS or ZZ?
        self.assertIsNone(r.ridgeline_part_number)
        self.assertEqual(r.flags, ["needs_human_review"])
        self.assertEqual({c.product.part_number for c in r.candidates[:2]}, {"RL171482", "RL177397"})

    def test_not_carried(self):
        for req in [
            LineRequest("NF-999120 Chlorine residual test kit", "NF-999120", "Chlorine residual test kit"),
            LineRequest("forklift tires 18x7-8 x4"),
        ]:
            with self.subTest(text=req.as_written):
                r = self.m.match(req)
                self.assertIsNone(r.ridgeline_part_number)
                self.assertEqual(r.flags, ["not_carried"])

    def test_unknown_part_number_without_description(self):
        r = self.m.match(LineRequest("NF-778812 x 4 (whatever you have thats equivalent)"))
        self.assertIsNone(r.ridgeline_part_number)
        self.assertEqual(r.flags, ["needs_human_review"])


class UnitTests(unittest.TestCase):
    def setUp(self):
        self.m = Matcher(CATALOG)

    def test_unit_mismatch_is_flagged(self):
        r = self.m.match(LineRequest("bolts 3/8 x 1 1/2 gr5", quantity=300, unit="EA"))
        self.assertEqual(r.ridgeline_part_number, "RL142504")
        self.assertIn("unit_mismatch", r.flags)
        self.assertTrue(r.needs_review)

    def test_pail_is_one_each(self):
        r = self.m.match(LineRequest("NF-310077 AW46 hyd oil 5 gal", "NF-310077", "AW46 hyd oil 5 gal", 6, "PAIL"))
        self.assertEqual(r.ridgeline_part_number, "RL107944")
        self.assertEqual(r.flags, [])


class LLMFallbackTests(unittest.TestCase):
    def test_llm_picks_among_retrieved_candidates(self):
        llm = FakeLLM(lambda cands: LLMChoice(cands[0].part_number, 0.9, "2RS is sealed"))
        r = Matcher(CATALOG, llm=llm).match(LineRequest("6204 bearing"))
        self.assertEqual(r.match_method, "llm")
        self.assertIn(r.ridgeline_part_number, llm.calls[0][1])
        self.assertTrue(r.needs_review)
        self.assertLessEqual(r.confidence, 0.70)

    def test_llm_answer_outside_candidates_is_rejected(self):
        llm = FakeLLM(LLMChoice("RL109071", 0.99, "motor"))
        r = Matcher(CATALOG, llm=llm).match(LineRequest("6204 bearing"))
        self.assertIsNone(r.ridgeline_part_number)
        self.assertIn("not a candidate", r.note)

    def test_llm_none_and_errors_abstain(self):
        for llm in (FakeLLM(LLMChoice(None, 0.0, "seal type not given")), FakeLLM(error=TimeoutError())):
            r = Matcher(CATALOG, llm=llm).match(LineRequest("6204 bearing"))
            self.assertIsNone(r.ridgeline_part_number)
            self.assertTrue(r.needs_review)

    def test_llm_not_used_when_rules_decide(self):
        llm = FakeLLM(LLMChoice("RL171482", 0.9, "x"))
        m = Matcher(CATALOG, llm=llm)
        m.match(LineRequest("20 ea 6204-2RS bearings"))                       # confident match
        m.match(LineRequest("Same grease cartridges as last order, 2 cases"))  # history reference
        m.match(LineRequest("Chlorine residual test kit"))                    # not carried
        self.assertEqual(llm.calls, [])


class ClaudeChooserTests(unittest.TestCase):
    """Request shape and response parsing, against a stub client (no network)."""

    def _chooser(self, text, stop_reason="end_turn"):
        from types import SimpleNamespace

        from quote_desk.llm import ClaudeChooser

        sent = {}

        def create(**kwargs):
            sent.update(kwargs)
            block = SimpleNamespace(type="text", text=text)
            return SimpleNamespace(stop_reason=stop_reason, content=[block])

        messages = SimpleNamespace(create=create)
        client = SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))
        return ClaudeChooser(client, "claude-opus-5-5"), sent

    def test_choice_is_parsed_and_constrained(self):
        cands = [CATALOG.by_part["RL171482"], CATALOG.by_part["RL177397"]]
        chooser, sent = self._chooser('{"part_number": "RL171482", "confidence": 0.8, "reason": "sealed"}')
        choice = chooser.choose("6204 sealed bearing", cands)
        self.assertEqual((choice.part_number, choice.confidence), ("RL171482", 0.8))
        enum = sent["output_config"]["format"]["schema"]["properties"]["part_number"]["enum"]
        self.assertEqual(enum, ["RL171482", "RL177397", "NONE"])

    def test_none_and_refusal_give_no_part_number(self):
        cands = [CATALOG.by_part["RL171482"]]
        chooser, _ = self._chooser('{"part_number": "NONE", "confidence": 0, "reason": "unclear"}')
        self.assertIsNone(chooser.choose("bearing", cands).part_number)
        chooser, _ = self._chooser("", stop_reason="refusal")
        self.assertIsNone(chooser.choose("bearing", cands).part_number)


class OpenAIChooserTests(unittest.TestCase):
    def _chooser(self, content, finish_reason="stop", model="gpt-4.1-2025-04-14"):
        from types import SimpleNamespace

        from quote_desk.llm import OpenAIChooser

        sent = {}

        def create(**kwargs):
            sent.update(kwargs)
            msg = SimpleNamespace(content=content, refusal=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return OpenAIChooser(client, model), sent

    def test_strict_schema_temperature_zero_and_seed(self):
        cands = [CATALOG.by_part["RL171482"], CATALOG.by_part["RL177397"]]
        chooser, sent = self._chooser('{"part_number": "RL177397", "confidence": 0.6, "reason": "zz"}')
        choice = chooser.choose("6204 shielded bearing", cands)
        self.assertEqual(choice.part_number, "RL177397")
        self.assertEqual((sent["temperature"], sent["seed"]), (0, 7))
        fmt = sent["response_format"]["json_schema"]
        self.assertTrue(fmt["strict"])
        self.assertEqual(fmt["schema"]["properties"]["part_number"]["enum"], ["RL171482", "RL177397", "NONE"])

    def test_reasoning_models_get_no_temperature(self):
        chooser, sent = self._chooser('{"part_number": "NONE", "confidence": 0, "reason": "x"}', model="gpt-5.4-mini")
        chooser.choose("bearing", [CATALOG.by_part["RL171482"]])
        self.assertNotIn("temperature", sent)

    def test_truncated_answer_gives_no_part_number(self):
        chooser, _ = self._chooser('{"part_number": "RL1', finish_reason="length")
        self.assertIsNone(chooser.choose("bearing", [CATALOG.by_part["RL171482"]]).part_number)


class LLMConfigTests(unittest.TestCase):
    def setUp(self):
        import os

        self._saved = {k: os.environ.pop(k, None) for k in ("LLM_API_KEY", "LLM_PROVIDER", "LLM_MODEL", "LLM_CACHE")}

    def tearDown(self):
        import os

        for k, v in self._saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def test_no_key_means_no_fallback(self):
        from quote_desk.llm import chooser_from_env

        self.assertIsNone(chooser_from_env(load_env_file=False))

    def test_provider_detected_from_key_prefix(self):
        import os

        from quote_desk.llm import ClaudeChooser, OpenAIChooser, chooser_from_env

        os.environ["LLM_CACHE"] = "off"
        os.environ["LLM_API_KEY"] = "sk-proj-test"
        self.assertIsInstance(chooser_from_env(load_env_file=False), OpenAIChooser)
        os.environ["LLM_API_KEY"] = "sk-ant-test"
        self.assertIsInstance(chooser_from_env(load_env_file=False), ClaudeChooser)

    def test_cache_answers_repeat_calls_without_the_model(self):
        import tempfile
        from pathlib import Path

        from quote_desk.llm import CachedChooser

        inner = FakeLLM(LLMChoice("RL171482", 0.6, "sealed"))
        cands = [CATALOG.by_part["RL171482"], CATALOG.by_part["RL177397"]]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cache.json"
            first = CachedChooser(inner, "m", path).choose("6204 bearing", cands)
            again = CachedChooser(inner, "m", path).choose("6204 bearing", cands)  # fresh object, same file
        self.assertEqual(first, again)
        self.assertEqual(len(inner.calls), 1)


class DiscontinuedTests(unittest.TestCase):
    def test_description_of_discontinued_product_returns_replacement(self):
        r = Matcher(CATALOG).match(LineRequest("hydraulic fitting jic -08 male 1/2 npt 90 deg elbow steel"))
        self.assertEqual((r.ridgeline_part_number, r.match_method), ("RL120374", "description"))
        self.assertIn("discontinued_replaced", r.flags)
        self.assertIn("RL150432 is discontinued", r.note)

    def test_discontinued_never_returned(self):
        m = Matcher(CATALOG)
        for req in [LineRequest("RL150432"), LineRequest("APX-HF-JIC08-90"), LineRequest("JIC -08 x 1/2 NPT 90 elbow")]:
            with self.subTest(text=req.as_written):
                r = m.match(req)
                self.assertEqual(r.ridgeline_part_number, "RL120374")
                self.assertIn("discontinued_replaced", r.flags)

    def test_discontinued_without_active_replacement_abstains(self):
        from dataclasses import replace

        from quote_desk.catalog import Catalog as Cat

        products = [replace(p, replaced_by=None) if p.part_number == "RL150432" else p for p in CATALOG.products]
        cat = Cat(products, [ref for refs in CATALOG.xref.values() for ref in refs])
        r = Matcher(cat).match(LineRequest("RL150432"))
        self.assertIsNone(r.ridgeline_part_number)
        self.assertIn("discontinued_no_replacement", r.flags)


class DecisionFieldTests(unittest.TestCase):
    """Every result carries confidence, method, review status and flags, consistently."""

    LINES = [
        LineRequest("RL159429 x 3"), LineRequest("RL150432"), LineRequest("RL999999"),
        LineRequest("APX-BB-6206ZZ"), LineRequest("APX-HF-JIC08-90"), LineRequest("NF-610338"),
        LineRequest("NF-610338 push to connect elbow 3/8"), LineRequest("MRD830180"),
        LineRequest("NF-534572", unit="CS"), LineRequest("NF-220418", "NF-220418", "2 in 316 stainless ball valve"),
        LineRequest("20 ea 6204-2RS bearings"), LineRequest("6204 bearing"), LineRequest("nitrile gloves L"),
        LineRequest("bolts 3/8 x 1 1/2 gr5", quantity=300, unit="EA"), LineRequest("Chlorine residual test kit"),
        LineRequest("Same grease cartridges as last order"), LineRequest('same as above but 1/2"'),
        LineRequest("NF-778812 x 4"), LineRequest(""),
    ]

    def test_invariants(self):
        from quote_desk.matcher import MATCH_METHODS, REVIEW_FLAGS

        m = Matcher(CATALOG)
        for req in self.LINES:
            with self.subTest(text=req.as_written):
                r = m.match(req)
                self.assertIsInstance(r.confidence, float)
                self.assertTrue(0.0 <= r.confidence <= 1.0)
                self.assertIsInstance(r.needs_review, bool)
                self.assertIsInstance(r.flags, list)
                if r.ridgeline_part_number is None:
                    self.assertIsNone(r.match_method)
                    self.assertEqual(r.confidence, 0.0)
                    self.assertTrue(r.needs_review)
                    self.assertTrue(r.flags, "an abstention must say why")
                else:
                    self.assertIn(r.ridgeline_part_number, CATALOG.by_part)
                    self.assertTrue(CATALOG.by_part[r.ridgeline_part_number].is_active)
                    self.assertIn(r.match_method, MATCH_METHODS)
                    self.assertEqual(r.needs_review, bool(set(r.flags) & REVIEW_FLAGS))
                    if r.confidence < MatchConfig().review_threshold:
                        self.assertIn("low_confidence", r.flags)

    def test_cross_reference_notes_become_flags(self):
        m = Matcher(CATALOG)
        self.assertIn("close_substitute", m.match(LineRequest("MRD830180")).flags)
        self.assertIn("pack_quantity_differs", m.match(LineRequest("NF-534572")).flags)

    def test_deterministic(self):
        first = [Matcher(CATALOG).match(r).output_fields() for r in self.LINES]
        second = [Matcher(Catalog.load()).match(r).output_fields() for r in self.LINES]
        self.assertEqual(first, second)


class OutputTests(unittest.TestCase):
    def test_output_fields_follow_schema(self):
        r = Matcher(CATALOG).match(LineRequest("RL159429 x 3"))
        out = r.output_fields()
        self.assertEqual(
            set(out) - {"note"},
            {"ridgeline_part_number", "match_method", "confidence", "needs_review", "flags"},
        )
        self.assertTrue(0 <= out["confidence"] <= 1)


if __name__ == "__main__":
    unittest.main()


class ReviewGateTests(unittest.TestCase):
    def test_review_decision_uses_the_reported_confidence(self):
        # 0.95 - 0.05 == 0.8999...: reported as 0.9, so it must pass a 0.90 gate.
        m = Matcher(CATALOG, config=MatchConfig(review_threshold=0.90))
        r = m._finish(MatchResult("RL120374", "cross_reference", 0.95 - 0.05, False, ["discontinued_replaced"]))
        self.assertEqual(r.confidence, 0.9)
        self.assertNotIn("low_confidence", r.flags)
        self.assertFalse(r.needs_review)

    def test_below_threshold_goes_to_review(self):
        m = Matcher(CATALOG, config=MatchConfig(review_threshold=0.90))
        r = m._finish(MatchResult("RL194646", "description", 0.88, False))
        self.assertEqual(r.flags, ["low_confidence"])
        self.assertTrue(r.needs_review)
