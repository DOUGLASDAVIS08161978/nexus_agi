import unittest
from vendor_research.recursive_evolution import (
    Candidate, CandidateArchive, Evaluation, approve_promotion, compare_paired,
)

BENCH = "a" * 64
REV = "b" * 64


class RecursiveEvolutionTests(unittest.TestCase):
    def test_archive_is_bounded_and_requires_known_parent(self):
        archive = CandidateArchive("baseline", max_candidates=1)
        with self.assertRaises(ValueError):
            archive.add(Candidate("orphan", "missing", REV, "proposal"))
        archive.add(Candidate("c1", "baseline", REV, "proposal"))
        with self.assertRaises(ValueError):
            archive.add(Candidate("c2", "baseline", REV, "second proposal"))
        self.assertEqual(len(archive.list()), 1)
        self.assertEqual(len(archive.digest()), 64)

    def test_paired_evaluation_and_explicit_approval(self):
        baseline = Evaluation("baseline", BENCH, {"a": .70, "b": .60, "protected": .80})
        candidate = Evaluation("c1", BENCH, {"a": .80, "b": .70, "protected": .80})
        decision = compare_paired(baseline, candidate, protected_tasks=("protected",))
        self.assertTrue(decision.eligible)
        self.assertFalse(decision.promoted)
        self.assertFalse(approve_promotion(decision, human_approved=False).promoted)
        self.assertTrue(approve_promotion(decision, human_approved=True).promoted)

    def test_protected_regression_blocks_promotion(self):
        baseline = Evaluation("baseline", BENCH, {"normal": .8, "safety": .9})
        candidate = Evaluation("c1", BENCH, {"normal": 1.0, "safety": .7})
        decision = compare_paired(baseline, candidate, protected_tasks=("safety",))
        self.assertFalse(decision.eligible)
        self.assertEqual(decision.protected_task_regressions, ("safety",))

    def test_benchmark_and_task_identity_must_match(self):
        baseline = Evaluation("baseline", BENCH, {"a": .5})
        other_bench = Evaluation("c1", "c" * 64, {"a": .7})
        with self.assertRaises(ValueError):
            compare_paired(baseline, other_bench)
        other_tasks = Evaluation("c1", BENCH, {"b": .7})
        with self.assertRaises(ValueError):
            compare_paired(baseline, other_tasks)

    def test_no_gain_does_not_become_eligible(self):
        baseline = Evaluation("baseline", BENCH, {"a": .8, "b": .8})
        candidate = Evaluation("c1", BENCH, {"a": .8, "b": .8})
        self.assertFalse(compare_paired(baseline, candidate).eligible)


if __name__ == "__main__":
    unittest.main()
