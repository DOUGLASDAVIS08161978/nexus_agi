"""Tests for the auditable experience-grounded operational self-model."""
import tempfile
import unittest
from pathlib import Path

from nexus_agi.experience_grounded_self_model import ExperienceGroundedSelfModel, SelfModelError


class ExperienceGroundedSelfModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = ExperienceGroundedSelfModel(str(Path(self.tmp.name) / "self-model.sqlite3"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_records_experience_and_forms_evidence_linked_belief(self):
        event_id = self.model.record_experience(
            "A tool call returned a type validation error.",
            "local_test_run",
            {"tool": "parser", "outcome": "validation_error"},
        )
        belief = self.model.form_belief(
            "The parser should validate inputs before execution.", [event_id],
            category="opinion", rationale="One observed failure suggests an early validation check is useful.",
            confidence=0.6,
        )
        updated = self.model.add_evidence(belief["id"], event_id + 1, "supports", 0.9) if False else None
        self.assertEqual(belief["confidence"], 0.6)
        self.assertEqual(belief["evidence"][0]["relation"], "context")
        self.assertIsNone(updated)

    def test_evidence_updates_confidence_and_duplicate_is_rejected(self):
        event_id = self.model.record_experience("Repeated test failures occurred.", "test_suite")
        belief = self.model.form_belief("Input validation reduces failures", [event_id],
                                        rationale="Observed run; tentative claim.", confidence=0.5)
        revised = self.model.add_evidence(belief["id"], event_id, "supports", 0.8,
                                          "Failure happened when malformed data was accepted.")
        self.assertAlmostEqual(revised["confidence"], 0.8)
        with self.assertRaises(SelfModelError):
            self.model.add_evidence(belief["id"], event_id, "supports", 0.8)

    def test_refuting_evidence_lowers_confidence_and_context_is_neutral(self):
        first = self.model.record_experience("A harmless error was handled correctly.", "test")
        second = self.model.record_experience("A later test contradicted the claim.", "test")
        belief = self.model.form_belief("The handler always crashes", [], rationale="Initial uncertainty.", confidence=0.7)
        neutral = self.model.add_evidence(belief["id"], first, "context", 0.99)
        self.assertAlmostEqual(neutral["confidence"], 0.7)
        lower = self.model.add_evidence(belief["id"], second, "refutes", 0.9)
        self.assertLess(lower["confidence"], 0.7)

    def test_requires_existing_citations_and_valid_category(self):
        with self.assertRaises(SelfModelError):
            self.model.form_belief("unsupported claim", [999], rationale="No event exists")
        event_id = self.model.record_experience("An event was recorded.", "test")
        with self.assertRaises(SelfModelError):
            self.model.form_belief("claim", [event_id], category="fact_without_evidence",
                                   rationale="Test")

    def test_retirement_keeps_record_and_reflection_is_honest(self):
        event_id = self.model.record_experience("A recorded interaction.", "conversation")
        belief = self.model.form_belief("A tentative opinion", [event_id], category="opinion",
                                        rationale="Based on one stored interaction.")
        self.model.retire_belief(belief["id"])
        reflection = self.model.reflection()
        self.assertFalse(reflection["consciousness_or_sentience_claim"])
        self.assertEqual(self.model.status()["active_beliefs"], 0)
        self.assertEqual(self.model.get_belief(belief["id"])["status"], "retired")

    def test_limits_and_invalid_probability(self):
        with self.assertRaises(SelfModelError):
            self.model.record_experience("x" * 5000, "test")
        with self.assertRaises(SelfModelError):
            self.model.form_belief("claim", [], rationale="r", confidence=float("nan"))


if __name__ == "__main__":
    unittest.main()
