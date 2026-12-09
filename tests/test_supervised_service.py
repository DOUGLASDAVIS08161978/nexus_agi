"""Tests for the explicit-stop supervised service loop."""
import threading
import unittest
from nexus_agi.supervised_service import ServiceConfig, ServiceLoopError, SupervisedServiceLoop


class SupervisedServiceTests(unittest.TestCase):
    def test_runs_until_external_stop_and_reports_status(self):
        stop = threading.Event()
        calls = []
        def cycle():
            calls.append(len(calls) + 1)
            if len(calls) == 2:
                stop.set()
            return {"cycle": len(calls)}
        loop = SupervisedServiceLoop(cycle, ServiceConfig(interval_seconds=1), stop)
        status = loop.run()
        self.assertEqual(len(calls), 2)
        self.assertEqual(status["state"], "stopped")
        self.assertEqual(status["successes"], 2)
        self.assertTrue(status["shutdown_supported"])
        self.assertFalse(status["self_restart"])

    def test_max_cycles_bounds_run(self):
        calls = []
        loop = SupervisedServiceLoop(lambda: calls.append(1), ServiceConfig(interval_seconds=1, max_cycles=2))
        status = loop.run()
        self.assertEqual(len(calls), 2)
        self.assertEqual(status["cycles"], 2)
        self.assertEqual(status["state"], "stopped")

    def test_failures_are_counted_and_loop_can_be_stopped(self):
        stop = threading.Event()
        def failing_cycle():
            stop.set()
            raise RuntimeError("expected test failure")
        loop = SupervisedServiceLoop(failing_cycle, ServiceConfig(interval_seconds=1), stop)
        status = loop.run()
        self.assertEqual(status["failures"], 1)
        self.assertIn("expected test failure", status["last_error"])

    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ServiceLoopError):
            ServiceConfig(interval_seconds=0)
        with self.assertRaises(ServiceLoopError):
            ServiceConfig(max_cycles=0)
        with self.assertRaises(ServiceLoopError):
            SupervisedServiceLoop(None)


if __name__ == "__main__":
    unittest.main()
