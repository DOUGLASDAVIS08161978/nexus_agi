import tempfile
import unittest
from pathlib import Path
from .research_vm import CausalTPM, GlobalWorkspace, StrangeLoopMonitor, run_experiment

class OmegaResearchTests(unittest.TestCase):
    def test_workspace_selects_highest_salience(self):
        w=GlobalWorkspace(); self.assertEqual(w.select([{"name":"a","salience":.1},{"name":"b","salience":.8}])["name"],"b")
    def test_monitor_is_bounded(self):
        m=StrangeLoopMonitor(window=3)
        for n in range(20): m.observe(n)
        self.assertLessEqual(len(m.errors),3); self.assertLessEqual(len(m.signatures),3)
    def test_causal_metric_is_not_phi(self):
        r=CausalTPM().report(); self.assertIn("not IIT Phi",r["measure"]); self.assertEqual(len(r["rows"]),4)
    def test_holdout_not_used_for_selection_and_shift_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            r=run_experiment(Path(d)/"test.sqlite")
        self.assertFalse(r["holdout_used_for_selection"]); self.assertTrue(r["shift_alarm"])
        self.assertEqual(r["deployment_recommendation"],"retain_baseline_pending_more_evidence")
        self.assertTrue(r["journal"]["valid"])

if __name__=="__main__": unittest.main()
