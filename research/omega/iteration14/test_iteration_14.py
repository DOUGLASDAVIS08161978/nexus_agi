import tempfile, unittest
from pathlib import Path
from omega_iteration_14 import Candidate, RecursiveImprovementLab, run_experiment

class Iteration14Tests(unittest.TestCase):
    def test_candidate_hash_is_stable(self):
        self.assertEqual(Candidate.build("p",.5,1,8).candidate_id,Candidate.build("p",.5,1,8).candidate_id)
    def test_run_bounds(self):
        with self.assertRaises(ValueError): run_experiment(2,"unused.jsonl")
    def test_requires_five_rolling_windows(self):
        with tempfile.TemporaryDirectory() as d:
            lab=RecursiveImprovementLab(Path(d)/"ledger.jsonl")
            c,_=lab.propose(range(10,15))
            with self.assertRaises(ValueError): lab.verify_and_promote(c,[1,2,3,4])
    def test_rejected_candidate_does_not_replace_active(self):
        with tempfile.TemporaryDirectory() as d:
            lab=RecursiveImprovementLab(Path(d)/"ledger.jsonl")
            c=Candidate.build(lab.active.candidate_id,0,0,8)
            result=lab.verify_and_promote(c,range(100,105))
            self.assertEqual(result["decision"],"rejected")
            self.assertEqual(lab.active.candidate_id,lab.baseline.candidate_id)
    def test_ledger_is_append_only_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"ledger.jsonl"; lab=RecursiveImprovementLab(p)
            c,_=lab.propose(range(10,15)); lab.verify_and_promote(c,range(90,95))
            lines=p.read_text().splitlines()
            self.assertGreaterEqual(len(lines),3)
            self.assertIn("promotion_decision",p.read_text())

if __name__=="__main__": unittest.main(verbosity=2)
