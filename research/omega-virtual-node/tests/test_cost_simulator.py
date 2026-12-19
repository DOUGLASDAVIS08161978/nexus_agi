import unittest
from scripts.cost_simulator import estimate_monthly_cost

class CostSimulatorTests(unittest.TestCase):
    def test_cpu_only_monthly_cost(self):
        e = estimate_monthly_cost(cpu_hourly_usd=0.025, storage_monthly_usd=5.0)
        self.assertAlmostEqual(e.cpu_compute, 18.25)
        self.assertAlmostEqual(e.total, 23.25)
        self.assertTrue(e.within_budget)

    def test_optional_gpu_burst_cost(self):
        e = estimate_monthly_cost(
            cpu_hourly_usd=0.025, storage_monthly_usd=5.0,
            gpu_hourly_usd=0.40, gpu_hours=20, budget_usd=100,
        )
        self.assertAlmostEqual(e.total, 31.25)
        self.assertTrue(e.within_budget)

    def test_budget_overrun(self):
        e = estimate_monthly_cost(cpu_hourly_usd=0.10, storage_monthly_usd=10, budget_usd=50)
        self.assertFalse(e.within_budget)

    def test_negative_input_rejected(self):
        with self.assertRaises(ValueError):
            estimate_monthly_cost(cpu_hourly_usd=-0.1, storage_monthly_usd=0)

if __name__ == "__main__":
    unittest.main()
