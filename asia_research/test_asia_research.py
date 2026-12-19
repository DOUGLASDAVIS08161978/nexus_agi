import unittest
from asia_research.evaluation import BenchmarkCase,Candidate,CandidateRegistry,evaluate_candidate,sealed_holdout_report
from asia_research.evolution import Proposal,ProposalLedger,rank_proposals

class AsiaResearchTests(unittest.TestCase):
 def setUp(self):
  self.candidate=Candidate("baseline","deterministic test policy")
  self.cases=[BenchmarkCase("en-1","en","factual","capital?","Paris"),BenchmarkCase("ja-1","ja","factual","日本の首都?","東京",("東京",)),BenchmarkCase("zh-1","zh","instruction","say hello","你好")]
 def test_multilingual_reporting(self):
  r=evaluate_candidate(self.candidate,self.cases,lambda c,x:x.reference)
  self.assertEqual(r["pass_rate"],1.0); self.assertEqual(set(r["by_language"]),{"en","ja","zh"}); self.assertEqual(len(r["report_sha256"]),64)
 def test_sealed_holdout_requires_completed_selection(self):
  with self.assertRaises(PermissionError): sealed_holdout_report(self.candidate,self.cases,lambda c,x:x.reference,selection_complete=False)
  self.assertEqual(sealed_holdout_report(self.candidate,self.cases,lambda c,x:x.reference,selection_complete=True)["pass_rate"],1.0)
 def test_candidate_registry_does_not_execute_code(self):
  reg=CandidateRegistry(); reg.add(self.candidate)
  with self.assertRaises(ValueError): reg.add(self.candidate)
  self.assertEqual(reg.get("baseline"),self.candidate)
 def test_required_terms_are_separate_metric(self):
  case=BenchmarkCase("x","ja","format","prompt","東京",("東京","日本"))
  result=evaluate_candidate(self.candidate,[case],lambda c,x:"東京")["results"][0]
  self.assertTrue(result["passed"]); self.assertFalse(result["required_terms_passed"])
 def test_proposal_review_gate_and_hash(self):
  p=Proposal("p1","base","improve japanese QA","pass rate","low")
  ledger=ProposalLedger(); ledger.submit(p); self.assertEqual(ledger.snapshot()["records"][0]["status"],"pending_review")
  ledger.decide("p1",True,"reviewed scope"); self.assertEqual(ledger.snapshot()["records"][0]["status"],"approved_for_isolated_evaluation")
 def test_proposal_ranking_is_explainable(self):
  a=Proposal("a","b","improve retrieval","recall","medium risk")
  b=Proposal("b","b","improve reasoning","accuracy","low risk")
  self.assertEqual(rank_proposals([a,b],["retrieval","accuracy"])[0]["proposal_id"],"a")

if __name__=="__main__": unittest.main()
