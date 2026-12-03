"""Extraction and end-to-end pipeline tests. Reads RFQ inputs, never the answer key."""

import json
import unittest
from pathlib import Path

from quote_desk.catalog import Catalog
from quote_desk.customers import CustomerResolver
from quote_desk.emails import parse_amendment
from quote_desk.extraction import extract
from quote_desk.lineparse import parse_line, parse_reference, replace_spec
from quote_desk.matcher import LineRequest, Matcher
from quote_desk.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
RFQS = ROOT / "ridgeline-quote-desk-data-pack" / "rfqs"
MATCHER = Matcher(Catalog.load())
VOCAB = MATCHER.vocabulary
CATALOG_BY = MATCHER.catalog.by_part


class LineParseTests(unittest.TestCase):
    def test_quantity_shapes(self):
        cases = [
            ("- 20 ea 6204-2RS bearings", 20, "EA", "6204-2RS bearings"),
            ("- 10 A42 v-belts", 10, None, "A42 v-belts"),
            ("- RL159429 x 3", 3, None, "RL159429"),
            ('- 1/2-13 x 2" grade 8 hex bolts, 2 boxes', 2, "BX", '1/2-13 x 2" grade 8 hex bolts'),
            ("- 3 HP TEFC motor, 1800 rpm, 3 phase - qty 2", 2, None, "3 HP TEFC motor, 1800 rpm, 3 phase"),
            ("- food grade grease cartridges - 3 cases", 3, "CS", "food grade grease cartridges"),
            ("bolts 3/8 x 1 1/2 gr5 - 300 (we usually get boxes)", 300, None, "bolts 3/8 x 1 1/2 gr5"),
            ("6205 bearings sealed qty 24", 24, None, "6205 bearings sealed"),
            ("forklift tires 18x7-8 x4", 4, None, "forklift tires 18x7-8"),
            ("#40 chain 10ft x 2 bx", 2, "BX", "#40 chain 10ft"),
        ]
        for text, qty, unit, desc in cases:
            with self.subTest(text=text):
                p = parse_line(text)
                self.assertEqual((p.quantity, p.unit, p.description), (qty, unit, desc))

    def test_sizes_and_codes_are_not_quantities(self):
        self.assertIsNone(parse_line("hex bolts 3/8 x 2").quantity)   # 2 in long
        self.assertIsNone(parse_line("5 HP motor").quantity)          # 5 horsepower
        self.assertIsNone(parse_line('2" flange gasket').quantity)    # 2 inch
        self.assertIsNone(parse_line("6205 bearings sealed").quantity)  # bearing code

    def test_vague_and_missing_quantities_are_flagged(self):
        p = parse_line("nitrile gloves L - a few boxes")
        self.assertEqual((p.quantity, p.unit, p.flags), (None, "BX", ["quantity_unclear"]))
        self.assertEqual(parse_line("o-rings 214 buna").flags, ["quantity_missing"])

    def test_remarks_are_kept(self):
        self.assertEqual(parse_line("NF-778812 x 4 (whatever you have thats equivalent)").remarks,
                         ["whatever you have thats equivalent"])

    def test_references_and_spec_swaps(self):
        self.assertEqual(parse_reference('same as above but 1/2"'), (None, '1/2"'))
        self.assertEqual(parse_reference("same as line 2"), (2, None))
        self.assertIsNone(parse_reference("Same grease cartridges as last order"))
        self.assertEqual(replace_spec('1" brass ball valve FP', '1/2"'), '1/2" brass ball valve FP')
        self.assertEqual(replace_spec("3 HP TEFC motor, 1800 rpm", "5HP", "3"), "5 HP TEFC motor, 1800 rpm")
        self.assertIsNone(replace_spec("shop towels", '1/2"'))


class AmendmentTests(unittest.TestCase):
    def test_grammar(self):
        a = parse_amendment("Nina - make the motor 5HP not 3, the 3 won't handle the new mixer.")
        self.assertEqual((a.kind, a.target, a.new, a.old), ("spec", "motor", "5HP", "3"))
        a = parse_amendment("And bump the gaskets to 40, we're doing both lines.")
        self.assertEqual((a.kind, a.target, a.quantity), ("quantity", "gaskets", 40))
        self.assertEqual(parse_amendment("Grease is fine as is.").kind, "confirm")
        self.assertEqual(parse_amendment("please drop the gloves").kind, "remove")
        self.assertIsNone(parse_amendment("the 3 won't handle the new mixer"))

    def test_forwarded_chain_uses_latest_instructions(self):
        rfq = extract(RFQS / "rfq_05_forwarded_chain.txt", VOCAB)
        self.assertEqual(len(rfq.lines), 3)  # changes update lines; nothing is duplicated
        motor, gaskets, grease = rfq.lines
        # The current requirement is what the line says; the outdated one is only in the note.
        self.assertEqual(motor.as_written, "5 HP TEFC motor, 1800 rpm, 3 phase - qty 2")
        self.assertEqual((motor.description, motor.quantity), ("5 HP TEFC motor, 1800 rpm, 3 phase", 2))
        self.assertIn("originally requested: '3 HP TEFC motor", motor.notes[0])
        self.assertEqual(gaskets.as_written, '2" flange gaskets 150# - qty 40')
        self.assertEqual((gaskets.quantity, gaskets.flags), (40, ["amended"]))
        self.assertIn("qty 20", gaskets.notes[0])
        self.assertEqual((grease.as_written, grease.quantity, grease.unit),
                         ("food grade grease cartridges - 3 cases", 3, "CS"))
        self.assertNotIn("amended", grease.flags)
        self.assertIn("kept as originally requested", grease.notes[0])

    def test_quantity_rewrite_handles_leading_quantities(self):
        from quote_desk.extraction import _replace_quantity

        self.assertEqual(_replace_quantity("20 ea 6204-2RS bearings", "6204-2RS bearings", 20, 30),
                         "30 ea 6204-2RS bearings")
        self.assertEqual(_replace_quantity("o-rings 214 buna", "o-rings 214 buna", None, 50),
                         "o-rings 214 buna - qty 50")

    def test_ambiguous_change_is_not_applied(self):
        text = ("From: a@lakeshorefoods.example\n\nmake the valve 1\" not 3/4\n\n"
                "---------- Original message ----------\nFrom: b@lakeshorefoods.example\n\n"
                "- 3/4 brass ball valve qty 2\n- 3/4 stainless ball valve qty 2\n")
        path = Path(self._tmp()) / "chain.txt"
        path.write_text(text)
        rfq = extract(path, VOCAB)
        self.assertTrue(all("amendment_unresolved" in ln.flags for ln in rfq.lines))
        self.assertTrue(any("unapplied change" in r for r in rfq.non_item_rows))

    def _tmp(self):
        import tempfile

        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        return d


class FormatTests(unittest.TestCase):
    def test_email_list(self):
        rfq = extract(RFQS / "rfq_01_email.txt", VOCAB)
        self.assertEqual(len(rfq.lines), 5)
        self.assertIn("mesafab.example", rfq.sender)

    def test_messy_email_without_bullets(self):
        rfq = extract(RFQS / "rfq_06_messy.txt", VOCAB)
        self.assertEqual([ln.as_written.split()[0] for ln in rfq.lines],
                         ["bolts", "nitrile", "NF-778812", "6205", "forklift", "o-rings"])
        self.assertEqual(rfq.non_item_rows, ["need asap for the crusher rebuild:"])

    def test_pdf_table(self):
        rfq = extract(RFQS / "rfq_02_clearwater.pdf", VOCAB)
        self.assertEqual(len(rfq.lines), 6)
        first = rfq.lines[0]
        self.assertEqual((first.part_number, first.description, first.quantity, first.unit),
                         ("APX-BB-6206ZZ", "Ball bearing 6206 ZZ shielded", 12, "EA"))
        self.assertTrue(rfq.non_item_rows[0].startswith("Ship to:"))

    def test_spreadsheet(self):
        rfq = extract(RFQS / "rfq_03_tricounty.xlsx", VOCAB)
        self.assertEqual(len(rfq.lines), 8)
        same = rfq.lines[2]
        self.assertEqual(same.description, '1/2" brass ball valve FP')
        self.assertIsNone(same.part_number)  # the 1" valve's part number must not carry over
        self.assertIn("resolved_reference", same.flags)
        self.assertEqual(rfq.lines[5].unit, "PAIL")
        self.assertEqual(rfq.non_item_rows, ["Deliver to Plant 2, 4100 County Rd 9. Dock closes 2pm."])

    def test_photo_without_transcriber_is_a_stub(self):
        rfq = extract(RFQS / "rfq_04_handwritten.png", VOCAB)
        self.assertTrue(rfq.stub_reason)
        self.assertEqual(rfq.lines, [])

    def test_photo_with_transcriber_uses_the_text_parser(self):
        text = "Ridgeline - pls quote\nKowalski Machine - Ed\n6205 2RS brgs x 30\nA48 belts x 8\nthx! need by Thurs"
        rfq = extract(RFQS / "rfq_04_handwritten.png", VOCAB, transcriber=lambda p: text)
        self.assertEqual([(ln.description, ln.quantity) for ln in rfq.lines],
                         [("6205 2RS brgs", 30), ("A48 belts", 8)])
        self.assertTrue(all("handwritten_ocr" in ln.flags for ln in rfq.lines))


class UnitRuleTests(unittest.TestCase):
    def test_bare_quantity_on_pack_product_is_unclear(self):
        r = MATCHER.match(LineRequest("bolts 3/8 x 1 1/2 gr5", description="bolts 3/8 x 1 1/2 gr5", quantity=300))
        self.assertEqual(r.ridgeline_part_number, "RL142504")
        self.assertIn("unit_unclear", r.flags)
        self.assertIn("quote 3 BX", r.note)

    def test_part_number_implies_the_sku_unit(self):
        r = MATCHER.match(LineRequest("RL159429 x 3", quantity=3))
        self.assertNotIn("unit_unclear", r.flags)


class UnitNormalizationTests(unittest.TestCase):
    def test_only_mappable_units_are_mapped(self):
        from quote_desk.units import normalize_unit

        for raw, unit in [("ea", "EA"), ("Each", "EA"), ("pcs", "EA"), ("box", "BX"), ("Boxes", "BX"),
                          ("case", "CS"), ("cs", "CS"), ("pair", "PR"), ("PK", "PK"),
                          ("PAIL", "PAIL"), ("drum", "DRUM"), ("", None), (None, None)]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_unit(raw), unit)

    def test_pail_is_one_each_only_for_pail_products(self):
        from quote_desk.units import as_each_for

        oil = CATALOG_BY["RL107944"]
        bearing = CATALOG_BY["RL171482"]
        self.assertTrue(as_each_for("PAIL", oil.unit, oil.description))
        self.assertFalse(as_each_for("PAIL", bearing.unit, bearing.description))

    def test_every_format_yields_normalized_units(self):
        from quote_desk.units import RIDGELINE_UNITS

        for name in ("rfq_01_email.txt", "rfq_02_clearwater.pdf", "rfq_03_tricounty.xlsx"):
            for ln in extract(RFQS / name, VOCAB).lines:
                with self.subTest(rfq=name, line=ln.as_written):
                    self.assertTrue(ln.unit is None or ln.unit in RIDGELINE_UNITS or ln.unit == "PAIL")


class CustomerNoteTests(unittest.TestCase):
    def test_note_answers_cross_reference_caution(self):
        r = MATCHER.match(LineRequest("NF-118204 3\" flange gasket 150#", "NF-118204",
                                      '3" flange gasket 150#', 40, "EA", notes=["1/16 thk"]))
        self.assertEqual(r.ridgeline_part_number, "RL124050")
        self.assertIn("answered by the customer's '1/16 thk'", r.note)
        self.assertGreaterEqual(r.confidence, 0.95)

    def test_pack_size_in_note_is_checked(self):
        ok = MATCHER.match(LineRequest("NF-505512", "NF-505512", "20x20x2 pleated filter MERV 8", 4, "CS",
                                       notes=["cs of 12"]))
        self.assertIn("agrees with RL149009", ok.note)
        bad = MATCHER.match(LineRequest("NF-505512", "NF-505512", "20x20x2 pleated filter MERV 8", 4, "CS",
                                        notes=["cs of 24"]))
        self.assertIn("customer_note_conflict", bad.flags)
        self.assertTrue(bad.needs_review)

    def test_notes_without_specs_are_ignored(self):
        r = MATCHER.match(LineRequest("NF-220418", "NF-220418", "3/4 brass ball valve FP", 15, "EA",
                                      notes=["if available"]))
        self.assertEqual(r.flags, [])


class FreeTextPartNumberTests(unittest.TestCase):
    def test_leading_part_numbers_are_lifted(self):
        rfq = extract(RFQS / "rfq_01_email.txt", VOCAB)
        self.assertEqual((rfq.lines[2].part_number, rfq.lines[2].quantity), ("RL159429", 3))
        self.assertTrue(all(ln.part_number is None for i, ln in enumerate(rfq.lines) if i != 2))
        messy = extract(RFQS / "rfq_06_messy.txt", VOCAB)
        self.assertEqual(messy.lines[2].part_number, "NF-778812")
        self.assertIsNone(messy.lines[3].part_number)  # "6205 bearings" is a model code, not a part number


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = Pipeline(MATCHER, CustomerResolver.load(), transcriber=None)  # deterministic
        cls.outputs = {p.stem: cls.pipeline.process(p) for p in sorted(RFQS.iterdir())}

    def test_every_rfq_passes_the_submission_schema(self):
        import check_submission as checker

        for stem, out in self.outputs.items():
            with self.subTest(rfq=stem):
                public = {k: v for k, v in out.items() if not k.startswith("_")}
                data = json.loads(json.dumps(public))
                fails, _ = checker._validate_output(data, stem)
                stub_fails: list = []
                checker._validate_stub(stem, data["lines"], stub_fails, [])
                self.assertEqual(fails + stub_fails, [])

    def test_customers(self):
        got = {k: v["customer_id"] for k, v in self.outputs.items()}
        self.assertEqual(got, {
            "rfq_01_email": "C1003", "rfq_02_clearwater": "C1007", "rfq_03_tricounty": "C1010",
            "rfq_04_handwritten": None, "rfq_05_forwarded_chain": "C1009", "rfq_06_messy": "C1008",
        })

    def test_output_unit_is_the_selling_unit_when_safe(self):
        lines = self.outputs["rfq_03_tricounty"]["lines"]
        oil = lines[5]
        self.assertEqual((oil["quantity"], oil["unit"], oil["ridgeline_part_number"]), (6, "EA", "RL107944"))
        self.assertIn("customer unit PAIL = 1 EA", oil["note"])
        self.assertNotIn("unit_mismatch", oil["flags"])
        messy = self.outputs["rfq_06_messy"]["lines"]
        self.assertIsNone(messy[0]["unit"])            # 300 bolts: pieces or boxes? not assumed
        self.assertTrue(messy[0]["needs_review"])

    def test_photo_is_a_review_stub_explaining_ocr(self):
        out = self.outputs["rfq_04_handwritten"]
        self.assertEqual(len(out["lines"]), 1)
        stub = out["lines"][0]
        self.assertEqual(stub["flags"], ["stub", "needs_human_review"])
        self.assertTrue(stub["needs_review"])
        self.assertIsNone(stub["ridgeline_part_number"])
        self.assertIn("requires OCR", stub["note"])

    def test_unknown_competitor_part_is_named(self):
        line = self.outputs["rfq_06_messy"]["lines"][2]
        self.assertIn("NF-778812 (Northfield Supply part number) not in the cross-reference", line["note"])

    def test_deterministic(self):
        again = {p.stem: self.pipeline.process(p) for p in sorted(RFQS.iterdir())}
        self.assertEqual(again, self.outputs)


if __name__ == "__main__":
    unittest.main()


class IncompleteInformationTests(unittest.TestCase):
    """rfq_06 rules: extract what is reliable, flag what is vague, assume nothing."""

    @classmethod
    def setUpClass(cls):
        pipeline = Pipeline(MATCHER, CustomerResolver.load(), transcriber=None)  # no LLM
        cls.lines = pipeline.process(RFQS / "rfq_06_messy.txt")["lines"]

    def test_open_substitution_is_flagged(self):
        line = self.lines[2]
        self.assertIn("ambiguous_substitution", line["flags"])
        self.assertIsNone(line["ridgeline_part_number"])
        self.assertTrue(line["needs_review"])
        for text in ("6205 bearings or equal", "gloves, any brand", "something similar to RL171482"):
            self.assertIn("ambiguous_substitution", extract_line(text).flags)
        self.assertNotIn("ambiguous_substitution", extract_line("6205 bearings sealed qty 24").flags)

    def test_vague_quantity_is_not_guessed(self):
        gloves = self.lines[1]
        self.assertIsNone(gloves["quantity"])
        self.assertIn("quantity_unclear", gloves["flags"])
        self.assertTrue(gloves["needs_review"])

    def test_unit_breaks_a_tie_deterministically_but_stays_in_review(self):
        gloves = self.lines[1]
        self.assertEqual((gloves["ridgeline_part_number"], gloves["match_method"], gloves["unit"]),
                         ("RL153354", "description", "BX"))
        self.assertLess(gloves["confidence"], 0.80)
        self.assertIn("only RL153354 is sold per BX", gloves["note"])

    def test_no_unit_invented_when_none_given(self):
        orings = self.lines[5]
        self.assertEqual((orings["quantity"], orings["unit"]), (None, None))
        bolts = self.lines[0]
        self.assertEqual((bolts["quantity"], bolts["unit"]), (300, None))
        self.assertIn("unit_unclear", bolts["flags"])

    def test_unknown_items_are_not_matched(self):
        self.assertEqual(self.lines[4]["flags"], ["not_carried"])
        self.assertIsNone(self.lines[4]["ridgeline_part_number"])


def extract_line(text):
    from quote_desk.extraction import _line_from_text

    return _line_from_text(text)
