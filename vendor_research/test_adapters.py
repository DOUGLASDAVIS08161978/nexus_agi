import unittest
from vendor_research.adapters import Evidence,EvidenceLedger,WorkflowStep,BoundedWorkflow,GraphEvidenceIndex,DenseVectorIndex
from vendor_research.bridge import NexusResearchBridge
class AdapterTests(unittest.TestCase):
 def test_evidence_hash_and_duplicate(self):
  l=EvidenceLedger(); e=Evidence("e1","paper#3","supports claim",.8); self.assertEqual(len(l.add(e)),64)
  with self.assertRaises(ValueError): l.add(e)
 def test_workflow_approval_gate(self):
  w=BoundedWorkflow([WorkflowStep("research",lambda s:{"ok":1}),WorkflowStep("write",lambda s:{"written":1},("research",),True),WorkflowStep("verify",lambda s:{"verified":1},("write",))])
  a=w.run(); self.assertEqual(a["status"]["write"],"approval_required"); self.assertEqual(a["status"]["verify"],"blocked_by_dependency")
  self.assertTrue(w.run(approved_steps={"write"})["state"]["verified"])
 def test_workflow_cycle_and_duplicate_rejected(self):
  with self.assertRaises(ValueError): BoundedWorkflow([WorkflowStep("a",lambda s:{},("b",)),WorkflowStep("b",lambda s:{},("a",))])
  with self.assertRaises(ValueError): BoundedWorkflow([WorkflowStep("a",lambda s:{}),WorkflowStep("a",lambda s:{})])
 def test_graph_propagates_related_evidence(self):
  g=GraphEvidenceIndex(); g.add_node("a","episodic memory"); g.add_node("b","memory evidence provenance"); g.add_edge("a","b",.8)
  h=g.retrieve(["episodic"],max_hops=1); self.assertEqual(h[0]["node_id"],"a"); self.assertEqual(h[1]["node_id"],"b")
 def test_vector_cosine_order_and_guards(self):
  v=DenseVectorIndex(2,max_vectors=2); v.add("match",[1,0]); v.add("other",[0,1]); self.assertEqual(v.search([1,0])[0]["id"],"match")
  with self.assertRaises(ValueError): v.search([0,0])
  with self.assertRaises(ValueError): v.add("overflow",[1,1])
 def test_bridge_requires_explicit_writer(self):
  self.assertFalse(NexusResearchBridge().record("omega",{})["recorded"])
  events=[]; b=NexusResearchBridge(lambda n,p:events.append((n,p))); self.assertTrue(b.record("omega",{"cycle":13})["recorded"]); self.assertEqual(len(events),1)
if __name__=="__main__": unittest.main()
