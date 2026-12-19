import unittest
from omega_research.iteration12 import FeatureShiftMonitor, run_iteration12


class Iteration12Tests(unittest.TestCase):
    def test_reproducible(self):
        self.assertEqual(run_iteration12(), run_iteration12())

    def test_holdout_is_not_used_for_selection(self):
        report = run_iteration12()
        self.assertFalse(report["holdout_used_for_selection"])
        self.assertEqual(report["selection_data"], "validation_only")

    def test_feature_shift_monitor_flags_far_mean(self):
        monitor = FeatureShiftMonitor([0, 1, 2, 3, 4], threshold=2.0)
        self.assertFalse(monitor.inspect([0, 1, 2, 3])["feature_shift_detected"])
        self.assertTrue(monitor.inspect([30, 31, 32, 33])["feature_shift_detected"])

    def test_regimes_are_reported_separately(self):
        report = run_iteration12()
        self.assertFalse(report["feature_shift_checks"]["iid"]["feature_shift_detected"])\n        self.assertEqual(set(report["regimes"]), {
            "iid", "mild_target_shift", "severe_target_shift"
        })
        self.assertIn("percentile_95_interval",
                      report["paired_iid_gain_interval"])

    def test_empty_evaluation_rejected(self):
        from omega_research.iteration12 import _mse
        with self.assertRaises(ValueError):
            _mse([], 0.0)


if __name__ == "__main__":
    unittest.main()
