import unittest
from cookbook_experiments.evaluation import CaseResult, compare, summarize


class EvaluationTests(unittest.TestCase):
    def test_paired_comparison(self):
        old = [CaseResult("a", True, 10, 0.1), CaseResult("b", False, 20, 0.2)]
        new = [CaseResult("a", False, 12, 0.1), CaseResult("b", True, 15, 0.1)]
        result = compare(old, new)
        self.assertEqual(result["regressions"], ["a"])
        self.assertEqual(result["pass_rate_delta"], 0)
        self.assertEqual(result["candidate"]["mean_latency_ms"], 13.5)

    def test_mismatched_cases(self):
        with self.assertRaises(ValueError):
            compare([CaseResult("a", True, 0, 0)], [CaseResult("b", True, 0, 0)])

    def test_invalid_metrics(self):
        for value in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                CaseResult("a", True, value, 0)

    def test_duplicate_and_empty(self):
        row = CaseResult("a", True, 0, 0)
        for rows in [[], [row, row]]:
            with self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
