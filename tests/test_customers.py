"""Customer resolution tests. Uses the RFQ texts and hand-written snippets."""

import unittest
from pathlib import Path

from quote_desk.customers import CustomerResolver, _label_coverage, _name_tokens

RFQ_DIR = Path(__file__).resolve().parent.parent / "ridgeline-quote-desk-data-pack" / "rfqs"
R = CustomerResolver.load()


class DomainSpellingTests(unittest.TestCase):
    def test_domain_labels_spelled_from_name_words(self):
        self.assertEqual(_label_coverage("mesafab", _name_tokens("Mesa Fabrication")), 1.0)
        self.assertEqual(_label_coverage("clearwaterbottling", _name_tokens("Clearwater Bottling Co.")), 1.0)
        self.assertEqual(_label_coverage("granitepeak", _name_tokens("Granite Peak Mining")), 2 / 3)
        self.assertEqual(_label_coverage("fabmesa", _name_tokens("Mesa Fabrication")), 0.0)
        self.assertEqual(_label_coverage("mesafabx", _name_tokens("Mesa Fabrication")), 0.0)


class ResolveTests(unittest.TestCase):
    def test_email_rfqs(self):
        for name, expected in [
            ("rfq_01_email.txt", "C1003"),
            ("rfq_05_forwarded_chain.txt", "C1009"),
            ("rfq_06_messy.txt", "C1008"),
        ]:
            with self.subTest(rfq=name):
                m = R.resolve((RFQ_DIR / name).read_text(encoding="utf-8"))
                self.assertEqual(m.customer_id, expected)
                self.assertIn("email_domain", m.method)
                self.assertFalse(m.needs_review)

    def test_sender_domain_and_signature_agree(self):
        m = R.resolve((RFQ_DIR / "rfq_01_email.txt").read_text(encoding="utf-8"))
        self.assertEqual(m.method, "company_name+email_domain")
        self.assertGreaterEqual(m.confidence, 0.95)

    def test_name_and_footer_email_without_headers(self):
        text = "Clearwater Bottling Co.\nREQUEST FOR QUOTATION\nBuyer: Karen Ellis, kellis@clearwaterbottling.example"
        m = R.resolve(text)
        self.assertEqual((m.customer_id, m.method), ("C1007", "company_name+email_domain"))

    def test_company_name_only(self):
        m = R.resolve("Tri-County Water District - Request for Quotation\nBid # TCWD-26-117")
        self.assertEqual((m.customer_id, m.method), ("C1010", "company_name"))

    def test_own_domain_and_free_mail_are_ignored(self):
        m = R.resolve("From: joe@gmail.com\nTo: quotes@ridgelinesupply.example\nneed bearings")
        self.assertIsNone(m.customer_id)
        self.assertEqual(m.flags, ["customer_not_found"])

    def test_unknown_sender_is_not_guessed(self):
        m = R.resolve("From: bob@acme-widgets.example\nneed 10 bearings")
        self.assertIsNone(m.customer_id)
        self.assertTrue(m.needs_review)
        self.assertEqual(m.confidence, 0.0)

    def test_conflicting_evidence_abstains(self):
        m = R.resolve("From: a@mesafab.example\nPlease quote for Desert Sun Plastics")
        self.assertIsNone(m.customer_id)
        self.assertIn("customer_conflict", m.flags)

    def test_partial_domain_confidence_scales_with_coverage(self):
        m = R.resolve("From: ops@granitepeak.example\nquote please")  # 2 of 3 words
        self.assertEqual(m.customer_id, "C1008")
        self.assertFalse(m.needs_review)
        m = R.resolve("From: ops@mesa.example\nquote please")  # 1 of 2 words: could be the city
        self.assertEqual(m.customer_id, "C1003")
        self.assertIn("low_confidence", m.flags)
        self.assertTrue(m.needs_review)


if __name__ == "__main__":
    unittest.main()
