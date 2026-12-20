"""Long-horizon regression and maintainability tracking; no code execution."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import Iterable

@dataclass(frozen=True)
class TaskOutcome:
    task_id: str
    passed: bool
    duration_seconds: float = 0.0
    tests_total: int = 0
    tests_failed: int = 0
    def validate(self) -> None:
        if not self.task_id.strip(): raise ValueError("task_id is required")
        if not isfinite(self.duration_seconds) or self.duration_seconds < 0: raise ValueError("duration_seconds must be finite and >= 0")
        if self.tests_total < 0 or self.tests_failed < 0 or self.tests_failed > self.tests_total: raise ValueError("invalid test counts")
        if self.passed and self.tests_failed: raise ValueError("a passing task cannot report failed tests")

@dataclass(frozen=True)
class RevisionResult:
    revision: str
    outcomes: tuple[TaskOutcome, ...]
    def validate(self) -> None:
        if not self.revision.strip(): raise ValueError("revision is required")
        ids = [o.task_id for o in self.outcomes]
        if len(ids) != len(set(ids)): raise ValueError("duplicate task_id in revision")
        for outcome in self.outcomes: outcome.validate()

class RevisionLedger:
    """Append-only sequence of evaluated revisions with explicit regression attribution."""
    def __init__(self) -> None:
        self._revisions: list[RevisionResult] = []; self._seen: set[str] = set()
    def record_revision(self, revision: str, outcomes: Iterable[TaskOutcome]) -> dict:
        result = RevisionResult(revision, tuple(outcomes)); result.validate()
        if revision in self._seen: raise ValueError("revision already recorded")
        previous = {o.task_id:o for o in self._revisions[-1].outcomes} if self._revisions else {}
        current = {o.task_id:o for o in result.outcomes}
        regressions = sorted(k for k, old in previous.items() if old.passed and k in current and not current[k].passed)
        recoveries = sorted(k for k, new in current.items() if not previous.get(k, TaskOutcome(k, False)).passed and new.passed)
        retained = sorted(k for k, old in previous.items() if old.passed and current.get(k, TaskOutcome(k, False)).passed)
        pass_rate = sum(o.passed for o in result.outcomes)/len(result.outcomes) if result.outcomes else 0.0
        avg_duration = sum(o.duration_seconds for o in result.outcomes)/len(result.outcomes) if result.outcomes else 0.0
        report={"revision":revision,"task_count":len(current),"pass_rate":pass_rate,"average_duration_seconds":avg_duration,"regressions":regressions,"recoveries":recoveries,"retained_passes":retained,"regression_count":len(regressions)}
        self._revisions.append(result); self._seen.add(revision); return report
    def trend(self) -> list[dict]:
        return [{"revision":r.revision,"pass_rate":sum(o.passed for o in r.outcomes)/len(r.outcomes) if r.outcomes else 0.0,"task_count":len(r.outcomes)} for r in self._revisions]
    def summary(self) -> dict:
        if not self._revisions: return {"revision_count":0,"latest_pass_rate":0.0,"total_regressions":0}
        regressions=[]
        for i,r in enumerate(self._revisions):
            prev={o.task_id:o for o in self._revisions[i-1].outcomes} if i else {}; cur={o.task_id:o for o in r.outcomes}
            regressions.extend(k for k,v in prev.items() if v.passed and k in cur and not cur[k].passed)
        return {"revision_count":len(self._revisions),"latest_pass_rate":self.trend()[-1]["pass_rate"],"total_regressions":len(regressions)}
