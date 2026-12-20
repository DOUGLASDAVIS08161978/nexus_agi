"""SUPERNOVA Iteration 5: adaptive experiment planning and evidence gates.

The planner ranks proposals; the evaluator is a separate deterministic component.
No function in this module executes generated code, changes policy, or deploys.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite, log2, sqrt
from pathlib import Path
from statistics import mean, stdev
from statistics import NormalDist
from typing import Iterable
import fcntl
import json
import os


def _finite_number(name: str, value: object, *, minimum: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    hypothesis: str
    success_probability: float
    impact: float
    uncertainty_bits: float
    estimated_cost: float
    risk: float = 0.0

    def validate(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id is required")
        if not isinstance(self.hypothesis, str) or not self.hypothesis.strip():
            raise ValueError("hypothesis is required")
        for name, value in (("success_probability", self.success_probability),
                            ("impact", self.impact), ("uncertainty_bits", self.uncertainty_bits),
                            ("estimated_cost", self.estimated_cost), ("risk", self.risk)):
            _finite_number(name, value, minimum=0)
        if self.success_probability > 1 or self.risk > 1:
            raise ValueError("success_probability and risk must be in [0, 1]")


class ExperimentPlanner:
    """Ranks fixed proposals by expected information value per adjusted cost."""
    def __init__(self, risk_weight: float = 0.5, cost_weight: float = 1.0):
        _finite_number("risk_weight", risk_weight, minimum=0)
        _finite_number("cost_weight", cost_weight, minimum=0)
        self.risk_weight, self.cost_weight = risk_weight, cost_weight

    @staticmethod
    def entropy(probability: float) -> float:
        _finite_number("probability", probability, minimum=0)
        if probability > 1:
            raise ValueError("probability must be in [0, 1]")
        if probability in (0, 1):
            return 0.0
        return -(probability * log2(probability) +
                 (1 - probability) * log2(1 - probability))

    def score(self, item: Experiment) -> float:
        item.validate()
        information_value = item.impact * item.uncertainty_bits * (
            0.25 + self.entropy(item.success_probability))
        return information_value / (
            (1 + self.cost_weight * item.estimated_cost) *
            (1 + self.risk_weight * item.risk))

    def rank(self, experiments: Iterable[Experiment], limit: int = 10) -> list[dict]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        items = list(experiments)
        ids = [item.experiment_id for item in items]
        if len(ids) != len(set(ids)):
            raise ValueError("experiment IDs must be unique")
        scored = [(self.score(item), item) for item in items]
        scored.sort(key=lambda pair: (-pair[0], pair[1].experiment_id))
        return [{"rank": index + 1, "experiment_id": item.experiment_id,
                 "hypothesis": item.hypothesis, "score": round(score, 8)}
                for index, (score, item) in enumerate(scored[:limit])]


@dataclass(frozen=True)
class EvaluationPolicy:
    minimum_samples: int = 8
    minimum_relative_gain: float = 0.01
    familywise_alpha: float = 0.05
    comparisons: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.minimum_samples, bool) or not isinstance(self.minimum_samples, int):
            raise ValueError("minimum_samples must be an integer")
        if self.minimum_samples < 2:
            raise ValueError("minimum_samples must be >= 2")
        _finite_number("minimum_relative_gain", self.minimum_relative_gain, minimum=0)
        _finite_number("familywise_alpha", self.familywise_alpha, minimum=0)
        if self.familywise_alpha >= 1:
            raise ValueError("familywise_alpha must be < 1")
        if isinstance(self.comparisons, bool) or not isinstance(self.comparisons, int) or self.comparisons < 1:
            raise ValueError("comparisons must be a positive integer")


@dataclass(frozen=True)
class EvaluationResult:
    decision: str
    sample_count: int
    mean_gain: float
    lower_confidence_bound: float
    relative_gain: float
    constraints_passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_candidate(
    baseline: list[float],
    candidate: list[float],
    sample_ids: list[str],
    *,
    used_holdout_ids: set[str] | None = None,
    constraints: dict[str, bool] | None = None,
    policy: EvaluationPolicy = EvaluationPolicy(),
    lower_is_better: bool = True,
) -> EvaluationResult:
    """Paired normal-approximation screen on fresh holdouts; never promotes or deploys.

    The Bonferroni-adjusted one-sided lower bound is a screening statistic, not
    proof of a causal improvement. Confirm promising candidates on a new holdout.
    """
    if not isinstance(lower_is_better, bool):
        raise ValueError("lower_is_better must be Boolean")
    if not (len(baseline) == len(candidate) == len(sample_ids)):
        raise ValueError("paired scores and one sample ID per pair are required")
    if len(sample_ids) < policy.minimum_samples:
        raise ValueError(f"at least {policy.minimum_samples} samples are required")
    if any(not isinstance(item, str) or not item.strip() for item in sample_ids):
        raise ValueError("sample IDs must be non-empty strings")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample IDs must be unique")
    used = used_holdout_ids if used_holdout_ids is not None else set()
    if set(sample_ids) & used:
        raise ValueError("holdout sample reuse detected")
    if not isinstance(constraints, dict) or not constraints:
        raise ValueError("explicit Boolean constraints are required")
    if any(not isinstance(value, bool) for value in constraints.values()):
        raise ValueError("constraint values must be Boolean")
    for value in baseline + candidate:
        _finite_number("score", value)
    direction = 1 if lower_is_better else -1
    gains = [direction * (b - c) for b, c in zip(baseline, candidate)]
    average_gain = mean(gains)
    standard_error = stdev(gains) / sqrt(len(gains))
    adjusted_alpha = policy.familywise_alpha / policy.comparisons
    critical_value = NormalDist().inv_cdf(1 - adjusted_alpha)
    lower_bound = average_gain - critical_value * standard_error
    baseline_mean = abs(mean(baseline))
    reasons: list[str] = []
    if baseline_mean <= 1e-12:
        relative_gain = 0.0
        reasons.append("relative_gain_undefined_near_zero_baseline")
    else:
        relative_gain = average_gain / baseline_mean
        if relative_gain < policy.minimum_relative_gain:
            reasons.append("minimum_relative_gain_not_met")
    if lower_bound <= 0:
        reasons.append("adjusted_confidence_bound_not_positive")
    constraints_ok = all(constraints.values())
    if not constraints_ok:
        reasons.append("constraint_failed")
    decision = "eligible_for_human_review" if not reasons else "rejected"
    return EvaluationResult(decision, len(gains), average_gain, lower_bound,
                            relative_gain, constraints_ok, tuple(reasons))


GENESIS = "0" * 64


class HashChainJournal:
    """Append-only, hash-chained JSONL journal with locked, fsynced appends."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _canonical(value: dict) -> bytes:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")

    @classmethod
    def _verify_lines(cls, raw: bytes) -> dict:
        previous, count = GENESIS, 0
        for count, line in enumerate(raw.splitlines(), 1):
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return {"ok": False, "records": count, "error": f"invalid JSON at line {count}"}
            if not isinstance(record, dict) or "hash" not in record:
                return {"ok": False, "records": count, "error": f"invalid record at line {count}"}
            digest = record["hash"]
            body = {key: value for key, value in record.items() if key != "hash"}
            if body.get("previous_hash") != previous:
                return {"ok": False, "records": count, "error": f"chain break at line {count}"}
            try:
                expected = sha256(cls._canonical(body)).hexdigest()
            except (TypeError, ValueError):
                return {"ok": False, "records": count, "error": f"non-canonical record at line {count}"}
            if digest != expected:
                return {"ok": False, "records": count, "error": f"hash mismatch at line {count}"}
            previous = digest
        return {"ok": True, "records": count, "head": previous}

    def verify(self) -> dict:
        if not self.path.exists():
            return {"ok": True, "records": 0, "head": GENESIS}
        with self.path.open("rb") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            try:
                return self._verify_lines(stream.read())
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def append(self, event: dict) -> dict:
        if not isinstance(event, dict) or not event:
            raise ValueError("event must be a non-empty dictionary")
        if "hash" in event or "previous_hash" in event:
            raise ValueError("event cannot override journal integrity fields")
        # Validate JSON before acquiring the lock; reject NaN, Infinity and custom objects.
        self._canonical(event)
        with self.path.open("a+b") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                stream.seek(0)
                status = self._verify_lines(stream.read())
                if not status["ok"]:
                    raise RuntimeError("journal integrity failure; refusing append")
                body = {**event, "previous_hash": status["head"]}
                digest = sha256(self._canonical(body)).hexdigest()
                record = {**body, "hash": digest}
                stream.seek(0, os.SEEK_END)
                stream.write(self._canonical(record) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
                return record
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
