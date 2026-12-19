"""Human-reviewed evolutionary proposal tracking without running generated programs."""
from __future__ import annotations
from dataclasses import dataclass,asdict
from typing import Iterable
import hashlib,json

@dataclass(frozen=True)
class Proposal:
    proposal_id:str
    parent_id:str
    hypothesis:str
    expected_metric:str
    risk_note:str
    def __post_init__(self):
        if not all(x.strip() for x in (self.proposal_id,self.parent_id,self.hypothesis,self.expected_metric,self.risk_note)):
            raise ValueError("all proposal fields are required")

class ProposalLedger:
    """Append-only record of candidate ideas and review decisions."""
    def __init__(self): self._records={}
    def submit(self,proposal:Proposal):
        if proposal.proposal_id in self._records: raise ValueError("duplicate proposal id")
        self._records[proposal.proposal_id]={"proposal":proposal,"status":"pending_review","decision_note":None}
    def decide(self,proposal_id:str,approved:bool,decision_note:str):
        if proposal_id not in self._records: raise KeyError(proposal_id)
        if not decision_note.strip(): raise ValueError("decision note required")
        self._records[proposal_id]["status"]="approved_for_isolated_evaluation" if approved else "rejected"
        self._records[proposal_id]["decision_note"]=decision_note
    def snapshot(self):
        rows=[]
        for key in sorted(self._records):
            row=self._records[key]; rows.append({"proposal":asdict(row["proposal"]),"status":row["status"],"decision_note":row["decision_note"]})
        raw=json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(",",":"))
        return {"records":rows,"sha256":hashlib.sha256(raw.encode()).hexdigest(),"execution":"none; proposals are text only"}

def rank_proposals(proposals:Iterable[Proposal],priority_terms:Iterable[str])->list[dict]:
    """Transparent lexical triage only; no LLM judge or hidden quality claims."""
    terms=tuple(t.casefold() for t in priority_terms if t.strip())
    scored=[]
    for p in proposals:
        text=" ".join((p.hypothesis,p.expected_metric,p.risk_note)).casefold()
        hits=sum(1 for term in terms if term in text)
        scored.append({"proposal_id":p.proposal_id,"priority_hits":hits,"ranking_basis":"count of matching reviewer-supplied terms"})
    return sorted(scored,key=lambda x:(-x["priority_hits"],x["proposal_id"]))
