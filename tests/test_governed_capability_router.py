"""Tests for the policy-gated capability router."""
import tempfile
import unittest
from pathlib import Path

from nexus_agi.governed_capability_router import CapabilityError, GovernedCapabilityRouter


class GovernedCapabilityRouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.router = GovernedCapabilityRouter(str(Path(self.tmp.name) / "audit.sqlite3"))
        self.calls = []
        self.router.register("text_word_count", "count words in supplied text", {"text": "string"},
                             "read_only", lambda values: {"count": len(values["text"].split())})
        self.router.register("publish_report", "publish report to an external service", {"report": "string"},
                             "external_effect", lambda values: self.calls.append(values["report"]) or {"published": True})

    def tearDown(self):
        self.tmp.cleanup()

    def test_route_returns_typed_proposal_without_side_effect(self):
        proposal = self.router.route("count words in text", {"text": "two words"})
        self.assertEqual(proposal["decision"], "selected")
        self.assertEqual(proposal["selected"]["name"], "text_word_count")
        self.assertFalse(self.calls)

    def test_read_only_dispatch_runs_and_is_audited(self):
        result = self.router.dispatch("count words in text", {"text": "one two three"})
        self.assertEqual(result["result"], {"count": 3})
        self.assertEqual(self.router.audit_log()[0]["decision"], "executed")

    def test_external_effect_requires_approval_and_records_denial(self):
        with self.assertRaises(CapabilityError):
            self.router.execute("publish_report", {"report": "draft"})
        self.assertFalse(self.calls)
        self.assertEqual(self.router.audit_log()[0]["decision"], "denied")
        result = self.router.execute("publish_report", {"report": "approved"}, approved=True)
        self.assertEqual(result["result"], {"published": True})
        self.assertEqual(self.calls, ["approved"])

    def test_contract_type_and_output_serialization_are_enforced(self):
        with self.assertRaises(CapabilityError):
            self.router.execute("text_word_count", {"text": 123})
        self.router.register("bad_output", "test invalid output", {}, "read_only", lambda _: object())
        with self.assertRaises(CapabilityError):
            self.router.execute("bad_output", {})
        self.assertEqual(self.router.audit_log()[0]["decision"], "error")

    def test_unknown_capability_and_empty_audit_limit(self):
        with self.assertRaises(CapabilityError):
            self.router.execute("missing", {})
        with self.assertRaises(CapabilityError):
            self.router.audit_log(0)


if __name__ == "__main__":
    unittest.main()
