"""Deterministic source mutation catalog and externally supplied kill results."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from typing import Callable

@dataclass(frozen=True)
class Mutation:
    mutation_id: str
    description: str
    transform: Callable[[str], str]

@dataclass(frozen=True)
class MutationResult:
    mutation_id: str
    source_digest: str
    applied: bool
    killed: bool
    independent_suite_id: str
    detail: str = ""
    def validate(self) -> None:
        if not self.mutation_id.strip() or not self.independent_suite_id.strip(): raise ValueError("mutation and independent suite IDs are required")
        if len(self.source_digest)!=64 or any(c not in "0123456789abcdef" for c in self.source_digest): raise ValueError("source_digest must be lowercase SHA-256")
        if self.killed and not self.applied: raise ValueError("a mutation cannot be killed if it was not applied")

class MutationCampaign:
    """Tracks outcomes; it never executes tests or assumes a test failure means mutation killed."""
    def __init__(self,campaign_id:str)->None:
        if not campaign_id.strip(): raise ValueError("campaign_id required")
        self.campaign_id=campaign_id; self._results:dict[str,MutationResult]={}
    @staticmethod
    def digest(source:str)->str: return sha256(source.encode("utf-8")).hexdigest()
    def record(self,result:MutationResult)->None:
        result.validate()
        if result.mutation_id in self._results: raise ValueError("mutation result already recorded")
        self._results[result.mutation_id]=result
    def summary(self)->dict:
        applied=[r for r in self._results.values() if r.applied]; killed=sum(r.killed for r in applied)
        return {"campaign_id":self.campaign_id,"mutations_recorded":len(self._results),"applied":len(applied),"killed":killed,"survived":len(applied)-killed,"mutation_score":killed/len(applied) if applied else None,"independent_suites":sorted({r.independent_suite_id for r in applied})}

def replace_once(old:str,new:str)->Callable[[str],str]:
    """Build a deterministic one-occurrence mutation; fail if source is ambiguous or absent."""
    if not old: raise ValueError("old text must be non-empty")
    def apply(source:str)->str:
        if source.count(old)!=1: raise ValueError("mutation target must occur exactly once")
        return source.replace(old,new,1)
    return apply
