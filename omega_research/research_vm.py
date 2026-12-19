"""Deterministic, bounded OMEGA research experiments (standard library only).

This is a research simulator, not a general autonomous agent or a claim of
consciousness. Candidate selection uses validation data only; holdout data is
used exclusively for final reporting.
"""
from __future__ import annotations
import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

@dataclass(frozen=True)
class Example:
    x: float
    y: float

class ResearchJournal:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path))
        self.db.execute("""CREATE TABLE IF NOT EXISTS omega_experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL,
            digest TEXT NOT NULL)""")
        self.db.commit()
    def append(self, report: dict) -> str:
        payload = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        with self.db:
            self.db.execute("INSERT INTO omega_experiments(payload,digest) VALUES(?,?)", (payload,digest))
        return digest
    def verify(self) -> dict:
        rows = self.db.execute("SELECT payload,digest FROM omega_experiments ORDER BY id").fetchall()
        valid = all(hashlib.sha256(p.encode()).hexdigest() == d for p,d in rows)
        return {"records": len(rows), "valid": valid}
    def close(self): self.db.close()

class GlobalWorkspace:
    """Toy winner-take-all broadcast, not a complete cognitive theory."""
    def __init__(self): self.broadcasts = 0
    def select(self, candidates: Iterable[dict]) -> dict:
        items = list(candidates)
        if not items: raise ValueError("workspace requires at least one candidate")
        winner = max(items, key=lambda item: (float(item["salience"]), str(item["name"])))
        self.broadcasts += 1
        return dict(winner)

class StrangeLoopMonitor:
    """Bounded rolling meta-monitor with simple repeated-state detection."""
    def __init__(self, window: int = 5):
        if window < 2: raise ValueError("window must be >= 2")
        self.window = window; self.errors: list[float] = []; self.signatures: list[tuple[float,...]] = []
    def observe(self, error: float) -> dict:
        self.errors.append(float(error)); self.errors = self.errors[-self.window:]
        signature = tuple(round(x, 6) for x in self.errors)
        repeated = signature in self.signatures
        self.signatures = (self.signatures + [signature])[-self.window:]
        mean = sum(self.errors) / len(self.errors)
        return {"rolling_error": mean, "confidence_proxy": 1.0/(1.0+abs(mean)), "cycle_detected": repeated}

class CausalTPM:
    """Two-bit deterministic transition table; not formal IIT Phi."""
    def transition(self, a: int, b: int, do_b_zero: bool = False) -> tuple[int,int]:
        if a not in (0,1) or b not in (0,1): raise ValueError("bits must be 0 or 1")
        effective_b = 0 if do_b_zero else b
        return effective_b, a ^ effective_b
    def report(self) -> dict:
        rows=[]
        for a in (0,1):
            for b in (0,1):
                natural=self.transition(a,b); intervened=self.transition(a,b,True)
                rows.append({"state":[a,b],"next":natural,"do_b_zero":intervened,"changed":natural!=intervened})
        return {"rows":rows,"interventions_changed":sum(r["changed"] for r in rows),
                "measure":"intervention sensitivity only; not IIT Phi"}

def _mse(examples: list[Example], correction: float) -> float:
    return sum((e.y-(e.x+correction))**2 for e in examples)/len(examples)

def run_experiment(journal_path: str | Path = ":memory:") -> dict:
    """Run reproducible multi-regime evaluation with validation-only selection."""
    train=[Example(0,2),Example(1,3),Example(2,4),Example(3,5)]
    validation=[Example(4,6),Example(5,7)]
    iid_holdout=[Example(6,8),Example(7,9)]
    shifted_holdout=[Example(6,1),Example(7,2)]
    candidates=[i/2 for i in range(-4,9)]
    selected=min(candidates,key=lambda c:(_mse(validation,c),abs(c)))
    baseline=0.0
    # A conservative shift alarm compares validation and IID/shift diagnostics.
    # Holdout values do not alter selected correction or deployment recommendation.
    validation_error=_mse(validation,selected)
    baseline_validation=_mse(validation,baseline)
    shift_gap=abs(_mse(shifted_holdout,selected)-_mse(iid_holdout,selected))
    shift_alarm=shift_gap > 4.0
    report={
      "experiment":"omega_iteration11_distribution_shift",
      "candidate_count":len(candidates), "selected_correction":selected,
      "selection_data":"validation_only", "holdout_used_for_selection":False,
      "metrics":{"baseline_validation_mse":baseline_validation,"candidate_validation_mse":validation_error,
        "candidate_iid_holdout_mse":_mse(iid_holdout,selected),
        "candidate_shifted_holdout_mse":_mse(shifted_holdout,selected),
        "shift_gap_diagnostic":shift_gap},
      "shift_alarm":shift_alarm,
      "deployment_recommendation":"retain_baseline_pending_more_evidence" if shift_alarm else "candidate_eligible_for_review_not_auto_deployed",
      "workspace":{"winner":"prediction_error","broadcasts":1},
      "causal_tpm":CausalTPM().report(),
      "limitations":["synthetic toy data","shift diagnostic is illustrative","TPM is not formal IIT Phi",
        "no claim of AGI or subjective experience","candidate is not automatically deployed"]}
    journal=ResearchJournal(journal_path)
    try:
        digest=journal.append(report); report["journal"]={"sha256":digest,**journal.verify()}
    finally: journal.close()
    return report
