import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from .aria_integration import ARIAAdaptiveSystem, SQLiteARIAStore
from .metacognitive_optimizer import MetacognitiveOptimizer


class ARIAIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.database = Path(self.directory.name) / "combined.sqlite"
        self.controller = MetacognitiveOptimizer(
            memory_path=self.database,
            seed=17,
        )
        self.system = ARIAAdaptiveSystem(
            self.controller,
            state_path=self.database,
        )
        self.addCleanup(self.system.close)
        self.addCleanup(self.controller.close)
        self.addCleanup(self.directory.cleanup)

    def test_missions_milestones_and_journal_are_persistent(self):
        mission = self.system._store.create_mission(
            "Build a reproducible optimizer evaluation",
            priority=4,
        )
        mission = self.system._store.add_milestone(
            mission["id"],
            "Run the benchmark suite",
        )
        milestone_id = mission["milestones"][0]["id"]
        mission = self.system._store.complete_milestone(
            mission["id"],
            milestone_id,
        )
        mission = self.system._store.update_mission(
            mission["id"],
            status="paused",
            progress=35,
        )

        self.assertEqual(mission["status"], "paused")
        self.assertEqual(mission["progress"], 35)
        self.assertTrue(mission["milestones"][0]["completed"])
        self.assertEqual(
            self.system._store.verify_journal(),
            {"valid": True, "verified_entries": 4},
        )

        self.system.close()
        store = SQLiteARIAStore(self.database)
        self.addCleanup(store.close)
        restored = store.list_missions(status="paused")
        self.assertEqual(restored[0]["id"], mission["id"])
        self.assertEqual(store.verify_journal()["verified_entries"], 4)

    def test_hypothesis_evidence_retains_provenance_and_updates_confidence(self):
        hypothesis = self.system._store.create_hypothesis(
            "A larger evaluation budget improves this benchmark.",
            prior_confidence=0.5,
        )
        supported = self.system._store.add_evidence(
            hypothesis["id"],
            "A controlled run improved the median objective.",
            supports=True,
            weight=1,
            source="benchmark run #1",
        )
        self.assertAlmostEqual(supported["confidence"], 2 / 3)
        self.assertEqual(supported["status"], "open")
        self.assertEqual(supported["evidence"][0]["source"], "benchmark run #1")
        self.assertIn("not a calibrated probability", supported["confidence_note"])

        counterevidence = self.system._store.add_evidence(
            hypothesis["id"],
            "A second run did not improve the objective.",
            supports=False,
            weight=1,
            source="benchmark run #2",
        )
        self.assertAlmostEqual(counterevidence["confidence"], 0.5)
        self.assertEqual(len(counterevidence["evidence"]), 2)

    def test_journal_detects_record_tampering(self):
        self.system._store.record_event("test_event", {"value": "original"})
        with sqlite3.connect(self.database) as connection:
            connection.execute(
                "UPDATE aria_journal SET details_json = ? WHERE sequence = 1",
                ('{"value":"changed"}',),
            )

        verification = self.system._store.verify_journal()
        self.assertFalse(verification["valid"])
        self.assertEqual(verification["invalid_sequence"], 1)

    def test_model_tools_are_fixed_and_writes_wait_for_human_approval(self):
        tools = {item["name"]: item for item in self.system.tool_catalog()}
        self.assertNotIn("shell", tools)
        self.assertNotIn("tool_create", tools)
        self.assertNotIn("source_edit", tools)
        self.assertEqual(tools["mission_add"]["mode"], "requires_human_approval")

        proposal = self.system.request_tool(
            "mission_add",
            {"description": "Review the research results", "priority": 3},
        )
        self.assertEqual(proposal["status"], "awaiting_human_approval")
        self.assertEqual(self.system._store.list_missions(), [])
        proposal_id = proposal["proposal"]["id"]

        with self.assertRaises(PermissionError):
            self.system.approve_tool_proposal(
                proposal_id,
                approver="Douglas",
                confirmation="yes",
            )
        self.assertEqual(self.system._store.list_missions(), [])

        result = self.system.approve_tool_proposal(
            proposal_id,
            approver="Douglas",
            confirmation=f"APPROVE {proposal_id}",
        )
        self.assertEqual(result["status"], "approved_and_executed")
        self.assertEqual(
            self.system._store.list_missions()[0]["description"],
            "Review the research results",
        )

    def test_commitments_and_handoffs_require_review_and_preserve_context(self):
        commitment = self.system.request_tool(
            "commitment_add",
            {
                "promiser": "Douglas",
                "promisee": "Project",
                "statement": "Review the benchmark results",
                "context": "After the next run",
            },
        )
        self.assertEqual(commitment["status"], "awaiting_human_approval")
        commitment_id = commitment["proposal"]["id"]
        added = self.system.approve_tool_proposal(
            commitment_id,
            approver="Douglas",
            confirmation=f"APPROVE {commitment_id}",
        )["proposal"]["result"]
        self.assertEqual(added["status"], "pending")
        self.assertEqual(added["promiser"], "Douglas")

        with self.assertRaises(ValueError):
            self.system.request_tool(
                "commitment_resolve",
                {"commitment_id": added["id"], "status": "kept"},
            )
        resolution = self.system.request_tool(
            "commitment_resolve",
            {
                "commitment_id": added["id"],
                "status": "kept",
                "evidence": "Benchmark results reviewed",
            },
        )
        resolution_id = resolution["proposal"]["id"]
        resolved = self.system.approve_tool_proposal(
            resolution_id,
            approver="Douglas",
            confirmation=f"APPROVE {resolution_id}",
        )["proposal"]["result"]
        self.assertEqual(resolved["status"], "kept")

        handoff = self.system.request_tool(
            "session_handoff",
            {
                "summary": "The optimizer benchmark completed.",
                "author": "Douglas",
                "note_for_future": "Compare the next run against this baseline.",
            },
        )
        self.assertEqual(self.system._store.list_notes(unread_only=False), [])
        handoff_id = handoff["proposal"]["id"]
        saved = self.system.approve_tool_proposal(
            handoff_id,
            approver="Douglas",
            confirmation=f"APPROVE {handoff_id}",
        )["proposal"]["result"]
        self.assertIn("not evidence", saved["continuity_note"])

        context = self.system.request_tool("context_snapshot")["result"]
        self.assertEqual(context["recent_handoffs"][0]["summary"], saved["summary"])
        self.assertEqual(
            context["unread_notes"][0]["text"],
            "Compare the next run against this baseline.",
        )
        export = self.system.export_all()
        json.dumps(export, allow_nan=False)
        self.assertEqual(len(export["aria_integration"]["commitments"]), 1)
        self.assertEqual(len(export["aria_integration"]["session_handoffs"]), 1)
        with self.assertRaises(PermissionError):
            self.system._store.create_note(
                "Unapproved note",
                author="Douglas",
            )

    def test_proposed_code_is_reviewable_but_never_applied(self):
        source = Path(self.directory.name) / "sentinel.py"
        source.write_text("unchanged = True\n", encoding="utf-8")
        diff_text = "--- a/sentinel.py\n+++ b/sentinel.py\n+changed = True\n"
        response = self.system.request_tool(
            "change_proposal",
            {
                "name": "Example improvement",
                "rationale": "A proposal for manual review.",
                "diff_text": diff_text,
            },
        )

        self.assertEqual(response["status"], "proposal_saved_for_human_review")
        proposal_id = response["result"]["id"]
        reviewed = self.system.review_change_proposal(
            proposal_id,
            reviewer="Douglas",
            approve_for_manual_review=True,
            note="Reviewed; integrate manually if desired.",
        )
        self.assertEqual(reviewed["status"], "approved_for_manual_review")
        self.assertEqual(reviewed["diff_text"], diff_text)
        self.assertIn("not applied", reviewed["execution"])
        self.assertEqual(source.read_text(encoding="utf-8"), "unchanged = True\n")

    def test_benchmark_action_is_bounded_and_approval_gated(self):
        proposal = self.system.request_tool(
            "benchmark_run",
            {"problem": "sphere", "budget": 24},
        )
        self.assertEqual(proposal["status"], "awaiting_human_approval")
        with self.assertRaises(ValueError):
            self.system.request_tool(
                "benchmark_run",
                {"problem": "sphere", "budget": 10_000},
            )
        result = self.system.approve_tool_proposal(
            proposal["proposal"]["id"],
            approver="Douglas",
            confirmation=f"APPROVE {proposal['proposal']['id']}",
        )
        benchmark = result["proposal"]["result"]
        self.assertEqual(benchmark["problem"], "sphere")
        self.assertLessEqual(benchmark["evaluations"], 24)
        self.assertEqual(self.controller.inspect().run_number, 1)
        self.assertTrue(self.system._store.verify_journal()["valid"])

    def test_export_is_json_safe_and_forgetting_requires_exact_confirmation(self):
        self.controller.remember_user_fact("interests", "optimization")
        self.system._store.create_mission("Keep the memory export inspectable")
        export = self.system.export_all()
        json.dumps(export, allow_nan=False)
        self.assertEqual(len(export["adaptive_agent"]["user_profile"]), 1)
        self.assertEqual(len(export["aria_integration"]["missions"]), 1)

        with self.assertRaises(PermissionError):
            self.system.forget_all(confirmation="yes")
        self.assertEqual(len(self.system._store.list_missions()), 1)

        result = self.system.forget_all(
            confirmation="FORGET ARIA AND ADAPTIVE MEMORY"
        )
        self.assertTrue(result["cleared"])
        self.assertEqual(self.controller.recall_user_profile(), [])
        self.assertEqual(self.system._store.list_missions(), [])
        self.assertEqual(self.system._store.verify_journal()["verified_entries"], 0)

    def test_unrecognized_tools_and_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            self.system.request_tool("run_shell", {"command": "echo unsafe"})
        with self.assertRaises(ValueError):
            self.system.request_tool(
                "mission_add",
                {
                    "description": "Invalid dynamic tool",
                    "python": "arbitrary code",
                },
            )
        with self.assertRaises(ValueError):
            self.system.request_tool(
                "evidence_add",
                {
                    "hypothesis_id": "missing",
                    "statement": "Evidence",
                    "supports": 1,
                    "weight": 0.5,
                    "source": "test",
                },
            )


if __name__ == "__main__":
    unittest.main()
