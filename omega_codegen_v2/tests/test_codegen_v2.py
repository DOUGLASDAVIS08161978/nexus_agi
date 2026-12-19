import subprocess,tempfile,unittest
from pathlib import Path
from omega_codegen_v2 import Candidate, CandidateReport, CodegenEngine, DockerSandbox, EventMemory, IntegrityError, PatchEvaluator, PatchPolicy, PolicyError, RunResult, Strategy, StrategyOptimizer

PATCH="""diff --git a/src/example.py b/src/example.py
index 1111111..2222222 100644
--- a/src/example.py
+++ b/src/example.py
@@ -1 +1 @@
-old
+new
"""
class FakeSandbox:
    def __init__(self,results): self.results=list(results); self.commands=[]
    def run(self,tree,argv): self.commands.append(list(argv)); return self.results.pop(0)
class FakeGenerator:
    def generate(self,task,strategy,memory,context): return [Candidate("c1",strategy.id,PATCH)]
class FakeReviewer:
    def review(self,task,candidate): return {"verdict":"concerns","severity":"high","findings":["edge case"],"test_gaps":[]}
class FakeEvaluator:
    def evaluate(self,repo,candidate,primary,independent):
        return CandidateReport(candidate.id,candidate.hash,["src/example.py"],True,True,"passed","ok",0.1)

class CodegenV2Tests(unittest.TestCase):
    def test_memory_chain_and_recall(self):
        with tempfile.TemporaryDirectory() as d:
            m=EventMemory(Path(d)/"events.jsonl"); m.append("result",{"category":"assertion","diagnosis":"edge case"})
            self.assertTrue(m.verify()["valid"]); self.assertEqual(len(m.recall("assertion")),1)
    def test_memory_detects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"events.jsonl"; m=EventMemory(p); m.append("x",{"v":1})
            p.write_text(p.read_text().replace('"v":1','"v":2'))
            with self.assertRaises(IntegrityError): m.verify()
    def test_memory_detects_full_tail_deletion(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"events.jsonl"; m=EventMemory(p); m.append("x",{"v":1}); m.append("y",{"v":2})
            p.write_text(p.read_text().splitlines()[0]+"\n")
            with self.assertRaises(IntegrityError): m.verify()
    def test_memory_missing_checkpoint_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"events.jsonl"; p.write_text('{"data":1}\\n')
            with self.assertRaises(IntegrityError): EventMemory(p)
    def test_patch_scope_and_protected_paths(self):
        policy=PatchPolicy(["src","tests"],["src/secret.py"])
        self.assertEqual(policy.validate(PATCH),["src/example.py"])
        with self.assertRaises(PolicyError): policy.validate(PATCH.replace("src/example.py","../../escape.py"))
        with self.assertRaises(PolicyError): policy.validate(PATCH.replace("src/example.py","src/secret.py"))
    def test_patch_rejects_symlink_and_rename(self):
        policy=PatchPolicy(["src"])
        with self.assertRaises(PolicyError): policy.validate(PATCH.replace("index 1111111..2222222 100644","new file mode 120000\\nindex 1111111..2222222 100644"))
        with self.assertRaises(PolicyError): policy.validate(PATCH+"rename from src/a\\nrename to src/b\\n")
    def test_strategy_bounds_and_learning(self):
        with tempfile.TemporaryDirectory() as d:
            memory=EventMemory(Path(d)/"events.jsonl"); optimizer=StrategyOptimizer(memory)
            strategy=optimizer.select(); optimizer.record(strategy,1.0)
            self.assertEqual(optimizer.n[strategy.id],1)
            with self.assertRaises(ValueError): Strategy("unsafe",candidates=50)
    def test_docker_requires_digest_and_rejects_shell(self):
        with self.assertRaises(ValueError): DockerSandbox("python:3.12")
        sandbox=DockerSandbox("python:3.12@sha256:"+"a"*64)
        with self.assertRaises(PolicyError): sandbox.run(Path("."),["bash","-lc","echo unsafe"])
    def test_evaluator_runs_independent_suite_only_after_primary_passes(self):
        with tempfile.TemporaryDirectory() as d:
            repo=Path(d)/"repo"; repo.mkdir()
            subprocess.run(["git","init","-q"],cwd=repo,check=True)
            subprocess.run(["git","config","user.email","test@example.invalid"],cwd=repo,check=True)
            subprocess.run(["git","config","user.name","Test"],cwd=repo,check=True)
            (repo/"src").mkdir(); (repo/"src/example.py").write_text("old\\n")
            subprocess.run(["git","add","."],cwd=repo,check=True); subprocess.run(["git","commit","-qm","base"],cwd=repo,check=True)
            fake=FakeSandbox([RunResult(True,0,"ok","",.01),RunResult(False,1,"","AssertionError",.02)])
            evaluator=PatchEvaluator(fake,PatchPolicy(["src"]))
            report=evaluator.evaluate(repo,Candidate("c","s",PATCH),["python","-m","pytest"],["python","-m","unittest"])
            self.assertFalse(report.passed); self.assertFalse(report.independent_passed); self.assertEqual(len(fake.commands),2)
            with self.assertRaises(ValueError): evaluator.evaluate(repo,Candidate("d","s",PATCH),["pytest"],["pytest"])
    def test_peer_review_is_recorded_but_never_auto_promotes(self):
        with tempfile.TemporaryDirectory() as d:
            repo=Path(d)/"repo"; repo.mkdir()
            subprocess.run(["git","init","-q"],cwd=repo,check=True)
            subprocess.run(["git","config","user.email","test@example.invalid"],cwd=repo,check=True)
            subprocess.run(["git","config","user.name","Test"],cwd=repo,check=True)
            (repo/"src").mkdir(); (repo/"src/example.py").write_text("old\n")
            subprocess.run(["git","add","."],cwd=repo,check=True)
            subprocess.run(["git","commit","-qm","base"],cwd=repo,check=True)
            memory=EventMemory(Path(d)/"events.jsonl")
            engine=CodegenEngine(FakeGenerator(),FakeEvaluator(),memory,FakeReviewer())
            result=engine.run("fix edge case",repo,["pytest"],["unittest"])
            self.assertEqual(result["promotion"],"HUMAN_REVIEW_REQUIRED")
            self.assertEqual(result["reports"][0]["peer_review"]["severity"],"high")
            self.assertTrue(any(e["type"]=="peer_review" for e in memory.events()))
    def test_candidate_hash_is_content_based(self):
        self.assertEqual(Candidate("a","s",PATCH).hash,Candidate("b","s",PATCH).hash)
    def test_chat_api_rejects_plain_http(self):
        from omega_codegen_v2.core import ChatAPI
        with self.assertRaises(ValueError): ChatAPI("http://example.invalid","model","KEY")

if __name__=="__main__": unittest.main()
