"""Deterministic evaluation helpers for comparing candidate model outputs.

Standalone experimental module; no provider calls or automatic deployment.
"""
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    passed: bool
    latency_ms: float
    cost_usd: float

    def __post_init__(self):
        if not self.case_id or not isinstance(self.passed, bool):
            raise ValueError("case_id and boolean passed required")
        if not (0 <= self.latency_ms < float("inf")) or not (0 <= self.cost_usd < float("inf")):
            raise ValueError("metrics must be finite and nonnegative")


def summarize(results: Iterable[CaseResult]) -> dict:
    rows = list(results)
    if not rows or len({r.case_id for r in rows}) != len(rows):
        raise ValueError("nonempty unique case IDs required")
    return {
        "count": len(rows),
        "pass_rate": sum(r.passed for r in rows) / len(rows),
        "mean_latency_ms": sum(r.latency_ms for r in rows) / len(rows),
        "total_cost_usd": sum(r.cost_usd for r in rows),
    }


def compare(baseline: Iterable[CaseResult], candidate: Iterable[CaseResult]) -> dict:
    old, new = list(baseline), list(candidate)
    a, b = summarize(old), summarize(new)
    if {r.case_id for r in old} != {r.case_id for r in new}:
        raise ValueError("comparison requires identical case IDs")
    previous = {r.case_id: r.passed for r in old}
    return {
        "baseline": a,
        "candidate": b,
        "pass_rate_delta": b["pass_rate"] - a["pass_rate"],
        "regressions": sorted(r.case_id for r in new if previous[r.case_id] and not r.passed),
    }
