"""Deterministic multilingual evaluation primitives; no model or dataset bundled."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Iterable
import hashlib, json, re

@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    language: str
    category: str
    prompt: str
    reference: str
    required_terms: tuple[str, ...] = ()
    def __post_init__(self):
        if not all(x.strip() for x in (self.case_id,self.language,self.category,self.prompt,self.reference)):
            raise ValueError("case metadata, prompt and reference are required")

@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    description: str
    answer_policy: str = "exact_reference"
    def __post_init__(self):
        if not self.candidate_id.strip() or not self.description.strip(): raise ValueError("candidate identity and description required")
        if self.answer_policy not in {"exact_reference","reference_contains"}: raise ValueError("unsupported answer policy")

class CandidateRegistry:
    """Stores immutable candidate descriptions; never loads or executes candidate code."""
    def __init__(self): self._items={}
    def add(self,candidate:Candidate):
        if candidate.candidate_id in self._items: raise ValueError("duplicate candidate id")
        self._items[candidate.candidate_id]=candidate
    def get(self,candidate_id): return self._items[candidate_id]
    def list(self): return tuple(self._items.values())

def normalize_text(value:str)->str:
    return re.sub(r"\\s+"," ",value).strip().casefold()

def score_answer(case:BenchmarkCase,answer:str,policy:str="exact_reference")->dict:
    if not isinstance(answer,str): raise TypeError("answer must be text")
    pred,ref=normalize_text(answer),normalize_text(case.reference)
    exact=pred==ref
    contains=(ref in pred) if ref else False
    required=[normalize_text(t) in pred for t in case.required_terms]
    return {
      "case_id":case.case_id,"language":case.language,"category":case.category,
      "exact_match":exact,"reference_contains":contains,
      "required_term_pass_rate":(sum(required)/len(required)) if required else None,
      "passed": exact if policy=="exact_reference" else contains,
      "required_terms_passed":all(required),
      "scoring_note":"string-based deterministic proxy; not semantic correctness"
    }

def evaluate_candidate(candidate:Candidate,cases:Iterable[BenchmarkCase],answer_fn)->dict:
    results=[]
    for case in cases:
      answer=answer_fn(candidate,case)
      result=score_answer(case,answer,candidate.answer_policy)
      results.append(result)
    if not results: raise ValueError("evaluation requires at least one case")
    langs={}
    for lang in sorted({r["language"] for r in results}):
      subset=[r for r in results if r["language"]==lang]
      langs[lang]={"cases":len(subset),"pass_rate":sum(r["passed"] for r in subset)/len(subset)}
    cats={}
    for cat in sorted({r["category"] for r in results}):
      subset=[r for r in results if r["category"]==cat]
      cats[cat]={"cases":len(subset),"pass_rate":sum(r["passed"] for r in subset)/len(subset)}
    payload={"candidate_id":candidate.candidate_id,"cases":len(results),"pass_rate":sum(r["passed"] for r in results)/len(results),"by_language":langs,"by_category":cats,"results":results,"execution":"answer_fn supplied by caller; candidate artifact itself was not executed"}
    canonical=json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    payload["report_sha256"]=hashlib.sha256(canonical.encode()).hexdigest()
    return payload

def sealed_holdout_report(candidate:Candidate,holdout_cases:Iterable[BenchmarkCase],answer_fn,*,selection_complete:bool)->dict:
    if not selection_complete: raise PermissionError("holdout is sealed until candidate selection is complete")
    report=evaluate_candidate(candidate,holdout_cases,answer_fn)
    report["holdout_role"]="final reporting only; do not use to tune or select candidate"
    return report
