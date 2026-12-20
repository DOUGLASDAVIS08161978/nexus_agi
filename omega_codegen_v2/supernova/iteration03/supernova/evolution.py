"""Evidence-gated, multi-objective archive for Supernova iteration 3.

This module ranks *evaluated* candidates. It never executes generated code and
never changes evaluator policy. Execution belongs in a disposable sandbox.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Iterable
import hashlib
import json


METRICS = ("quality", "generalization", "maintainability", "security", "efficiency")


@dataclass(frozen=True)
class Evaluation:
    quality: float
    generalization: float
    maintainability: float
    security: float
    efficiency: float
    tests_passed: bool
    independent_tests_passed: bool
    holdout_fresh: bool
    provenance_verified: bool
    evaluator_version: str

    def validate(self) -> None:
        for name in METRICS:
            value = getattr(self, name)
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if not self.evaluator_version.strip():
            raise ValueError("evaluator_version is required")

    @property
    def eligible(self) -> bool:
        self.validate()
        return all((self.tests_passed, self.independent_tests_passed,
                    self.holdout_fresh, self.provenance_verified))


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    parent_id: str | None
    strategy: str
    patch_digest: str
    evaluation: Evaluation
    metadata: dict = field(default_factory=dict)

    def validate(self) -> None:
        if not self.candidate_id.strip() or not self.strategy.strip():
            raise ValueError("candidate_id and strategy are required")
        if len(self.patch_digest) != 64 or any(c not in "0123456789abcdef" for c in self.patch_digest):
            raise ValueError("patch_digest must be a lowercase SHA-256 hex digest")
        self.evaluation.validate()


def dominates(a: Candidate, b: Candidate) -> bool:
    """True if a is no worse on every objective and strictly better on one."""
    av = [getattr(a.evaluation, m) for m in METRICS]
    bv = [getattr(b.evaluation, m) for m in METRICS]
    return all(x >= y for x, y in zip(av, bv)) and any(x > y for x, y in zip(av, bv))


class EvolutionArchive:
    """Append-only in-memory research archive with a Pareto frontier."""

    def __init__(self) -> None:
        self._items: dict[str, Candidate] = {}

    def add(self, candidate: Candidate) -> None:
        candidate.validate()
        if candidate.candidate_id in self._items:
            raise ValueError("candidate_id already exists")
        if not candidate.evaluation.eligible:
            raise ValueError("candidate failed one or more evidence gates")
        if candidate.parent_id is not None and candidate.parent_id not in self._items:
            raise ValueError("parent candidate is not in the archive")
        self._items[candidate.candidate_id] = candidate

    def get(self, candidate_id: str) -> Candidate:
        return self._items[candidate_id]

    def frontier(self) -> list[Candidate]:
        values = list(self._items.values())
        return [c for c in values if not any(dominates(other, c)
                for other in values if other.candidate_id != c.candidate_id)]

    def lineage(self, candidate_id: str) -> list[str]:
        chain, seen, current = [], set(), candidate_id
        while current is not None:
            if current in seen:
                raise ValueError("lineage cycle detected")
            seen.add(current)
            item = self.get(current)
            chain.append(current)
            current = item.parent_id
        return list(reversed(chain))

    def summary(self) -> dict:
        return {
            "candidate_count": len(self._items),
            "eligible_count": sum(c.evaluation.eligible for c in self._items.values()),
            "frontier_ids": sorted(c.candidate_id for c in self.frontier()),
            "evaluator_versions": sorted({c.evaluation.evaluator_version for c in self._items.values()}),
        }


@dataclass
class StrategyStats:
    attempts: int = 0
    successes: int = 0

    def update(self, success: bool) -> None:
        self.attempts += 1
        self.successes += int(success)

    @property
    def success_rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0


class StrategyBandit:
    """Deterministic UCB1 selector; exploration is bounded by explicit choices."""

    def __init__(self, strategies: Iterable[str], exploration: float = 1.414) -> None:
        names = tuple(dict.fromkeys(strategies))
        if not names or any(not n.strip() for n in names):
            raise ValueError("at least one non-empty strategy is required")
        if not isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and non-negative")
        self.stats = {name: StrategyStats() for name in names}
        self.exploration = exploration

    def choose(self) -> str:
        for name, stat in self.stats.items():
            if stat.attempts == 0:
                return name
        total = sum(s.attempts for s in self.stats.values())
        return max(self.stats, key=lambda n: (
            self.stats[n].success_rate +
            self.exploration * (2 * __import__("math").log(total) / self.stats[n].attempts) ** 0.5,
            n,
        ))

    def update(self, strategy: str, success: bool) -> None:
        if strategy not in self.stats:
            raise KeyError(strategy)
        self.stats[strategy].update(success)

    def snapshot(self) -> dict:
        return {k: asdict(v) for k, v in sorted(self.stats.items())}


def canonical_digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
