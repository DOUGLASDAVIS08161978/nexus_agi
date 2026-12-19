"""Bounded, evidence-first harness evolution primitives for Nexus AGI.

Clean-room implementation of general research patterns described by GEAR and
Darwin-Godel-Machine research. Candidate changes are inert metadata: this
module never edits source files, invokes a shell, imports candidate code, or
executes generated code. A trusted evaluator is supplied by the caller.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    parent_id: str
    revision_sha256: str
    proposal: str

    def __post_init__(self) -> None:
        if not self.candidate_id.strip() or not self.parent_id.strip():
            raise ValueError("candidate_id and parent_id are required")
        if len(self.revision_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.revision_sha256.lower()
        ):
            raise ValueError("revision_sha256 must be a 64-character hex digest")
        if not self.proposal.strip():
            raise ValueError("proposal must be non-empty")


@dataclass(frozen=True)
class Evaluation:
    candidate_id: str
    benchmark_sha256: str
    task_scores: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id is required")
        if len(self.benchmark_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.benchmark_sha256.lower()
        ):
            raise ValueError("benchmark_sha256 must be a SHA-256 digest")
        if not self.task_scores:
            raise ValueError("task_scores must not be empty")
        for task, score in self.task_scores.items():
            if not task.strip() or not 0.0 <= float(score) <= 1.0:
                raise ValueError("task names are required and scores must be in [0, 1]")

    @property
    def mean_score(self) -> float:
        return sum(float(v) for v in self.task_scores.values()) / len(self.task_scores)


@dataclass(frozen=True)
class PromotionDecision:
    candidate_id: str
    eligible: bool
    promoted: bool
    mean_gain: float
    protected_task_regressions: tuple[str, ...]
    reason: str


class CandidateArchive:
    """Bounded append-only candidate archive; stores proposals, never executes them."""

    def __init__(self, root_id: str, max_candidates: int = 128) -> None:
        if not root_id.strip() or max_candidates < 1:
            raise ValueError("root_id and positive max_candidates are required")
        self.root_id = root_id
        self.max_candidates = max_candidates
        self._items: dict[str, Candidate] = {}

    def add(self, candidate: Candidate) -> None:
        if candidate.candidate_id == self.root_id:
            raise ValueError("candidate cannot replace the root")
        if candidate.candidate_id in self._items:
            raise ValueError("duplicate candidate_id")
        if candidate.parent_id != self.root_id and candidate.parent_id not in self._items:
            raise ValueError("parent candidate must already exist in archive")
        if len(self._items) >= self.max_candidates:
            raise ValueError("candidate archive capacity reached")
        self._items[candidate.candidate_id] = candidate

    def get(self, candidate_id: str) -> Candidate:
        return self._items[candidate_id]

    def list(self) -> tuple[Candidate, ...]:
        return tuple(self._items.values())

    def digest(self) -> str:
        payload = [asdict(item) for item in self._items.values()]
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compare_paired(
    baseline: Evaluation,
    candidate: Evaluation,
    *,
    protected_tasks: Sequence[str] = (),
    max_protected_regression: float = 0.02,
    min_mean_gain: float = 0.01,
) -> PromotionDecision:
    """Compare exact paired tasks; benchmark identity and task sets must match."""
    if baseline.benchmark_sha256 != candidate.benchmark_sha256:
        raise ValueError("baseline and candidate must use the same benchmark digest")
    if set(baseline.task_scores) != set(candidate.task_scores):
        raise ValueError("paired evaluation requires identical task IDs")
    if max_protected_regression < 0 or min_mean_gain < 0:
        raise ValueError("regression and gain thresholds must be non-negative")

    deltas = {
        task: float(candidate.task_scores[task]) - float(baseline.task_scores[task])
        for task in baseline.task_scores
    }
    mean_gain = sum(deltas.values()) / len(deltas)
    regressions = tuple(sorted(
        task for task in protected_tasks
        if task in deltas and deltas[task] < -max_protected_regression
    ))
    eligible = mean_gain >= min_mean_gain and not regressions
    reason = (
        "meets paired-evaluation thresholds; human approval still required"
        if eligible else
        "protected-task regression detected" if regressions else
        "mean gain below promotion threshold"
    )
    return PromotionDecision(
        candidate_id=candidate.candidate_id,
        eligible=eligible,
        promoted=False,
        mean_gain=mean_gain,
        protected_task_regressions=regressions,
        reason=reason,
    )


def approve_promotion(decision: PromotionDecision, *, human_approved: bool) -> PromotionDecision:
    """Promotion is a separate explicit human action after independent review."""
    if not decision.eligible:
        return decision
    if not human_approved:
        return PromotionDecision(**{**asdict(decision), "promoted": False,
                                    "reason": "eligible but awaiting explicit human approval"})
    return PromotionDecision(**{**asdict(decision), "promoted": True,
                                "reason": "human-approved promotion"})
