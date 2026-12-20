import tempfile
import unittest
from pathlib import Path

from omega_codegen_v2.supernova.adaptive_research import (
    EvidenceLedger, ExperimentPlanner, FailureClusterer, Hypothesis,
    ResearchError, StrategySelector, compare_revisions, validate_holdout,
)


class PlannerTests(unittest.TestCase):
    def test_prioritizes_high_information_value_per_cost(self):
        planner = ExperimentPlanner()
        low = Hypothesis("low", "small gain", "pass_rate", .1, .2, 1, 10)
        high = Hypothesis("high", "large uncertain gain", "pass_rate", .5, .9, 3, 2)
        self.assertEqual(planner.plan([low, high])[0].hypothesis_id, "high")

    def test_invalid_cost_rejected(self):
        with self.assertRaises(ResearchError):
            ExperimentPlanner().score(Hypothesis("x", "test", "metric", 1, .5, 1, 0))

    def test_duplicate_hypothesis_ids_rejected(self):
        h = Hypothesis("x", "test", "metric", 1, .5, 1, 1)
        with self.assertRaises(ResearchError):
            ExperimentPlanner().plan([h, h])


class StrategyTests(unittest.TestCase):
    def test_each_strategy_explored_before_exploitation(self):
        selector = StrategySelector(["direct", "decompose"])
        self.assertEqual(selector.select(), "direct")
        selector.update("direct", .2)
        self.assertEqual(selector.select(), "decompose")

    def test_state_round_trip(self):
        selector = StrategySelector(["a", "b"])
        selector.update("a", .8)
        restored = StrategySelector(["a", "b"], selector.export_state())
        self.assertEqual(restored.export_state(), selector.export_state())

    def test_invalid_reward_rejected(self):
        with self.assertRaises(ResearchError):
            StrategySelector(["a"]).update("a", 1.2)


class FailureTests(unittest.TestCase):
    def test_related_failures_cluster(self):
        clusterer = FailureClusterer(.3)
        groups = clusterer.cluster([
            {"failure_id": "1", "summary": "timeout while waiting for network response"},
            {"failure_id": "2", "summary": "network response timeout during request"},
            {"failure_id": "3", "summary": "incorrect arithmetic boundary condition"},
        ])
        self.assertEqual(groups, [["1", "2"], ["3"]])

    def test_duplicate_failure_id_rejected(self):
        with self.assertRaises(ResearchError):
            FailureClusterer().cluster([
                {"failure_id": "x", "summary": "one"},
                {"failure_id": "x", "summary": "two"},
            ])


class LedgerTests(unittest.TestCase):
    def test_chain_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = EvidenceLedger(Path(directory) / "events.jsonl")
            ledger.append("hypothesis", {"id": "h1"})
            ledger.append("result", {"passed": True})
            self.assertEqual(ledger.verify()["count"], 2)

    def test_tampering_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            ledger = EvidenceLedger(path)
            ledger.append("result", {"score": 1})
            path.write_text(path.read_text().replace('"score": 1', '"score": 2'))
            with self.assertRaises(ResearchError):
                ledger.verify()

    def test_tail_deletion_detected_by_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            ledger = EvidenceLedger(path)
            ledger.append("one", {})
            ledger.append("two", {})
            path.write_text(path.read_text().splitlines()[0] + "\n")
            with self.assertRaises(ResearchError):
                ledger.verify()


class EvidenceTests(unittest.TestCase):
    def test_holdout_is_disjoint_unique_and_fresh(self):
        validate_holdout(["h1", "h2"], ["t1"], [])
        for args in [(["x", "x"], [], []), (["x"], ["x"], []), (["x"], [], ["x"])]:
            with self.assertRaises(ResearchError):
                validate_holdout(*args)

    def test_new_task_is_not_a_recovery(self):
        result = compare_revisions({"old": False}, {"old": True, "new": True})
        self.assertEqual(result["recoveries"], ["old"])
        self.assertEqual(result["new_tasks"], ["new"])

    def test_regression_and_retention(self):
        result = compare_revisions({"a": True, "b": True}, {"a": False, "b": True})
        self.assertEqual(result["regressions"], ["a"])
        self.assertEqual(result["retained"], ["b"])


if __name__ == "__main__":
    unittest.main()
