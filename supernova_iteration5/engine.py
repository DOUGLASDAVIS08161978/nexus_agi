"""SUPERNOVA Iteration 5: adaptive experiment planning and evidence gates.

Proposals are ranked deterministically. Candidate evaluation is independent of the
planner and can only return eligible_for_human_review, never deploy a candidate.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from hashlib import sha256
from math import log2, sqrt
from pathlib import Path
from statistics import mean, stdev
import json
import os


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
        if not self.experiment_id.strip() or not self.hypothesis.strip():
            raise ValueError("experiment_id and hypothesis are required")
        for name, value in (("success_probability", self.success_probability),
                            ("impact", self.impact), ("uncertainty_bits", self.uncertainty_bits),
                            ("estimated_cost", self.estimated_cost), ("risk", self.risk)):
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.success_probability > 1 or self.risk > 1:
            raise ValueError("success_probability and risk must be in [0, 1]")


class ExperimentPlanner:
    """Ranks fixed proposals by expected information-value per adjusted cost."""
    def __init__(self, risk_weight: float = 0.5, cost_weight: float = 1.0):
        if risk_weight < 0 or cost_weight < 0:
            raise ValueError("weights must be non-negative")
        self.risk_weight, self.cost_weight = risk_weight, cost_weight

    @staticmethod
    def entropy(p: float) -> float:
        if not 0 <= p <= 1:
            raise ValueError("probability must be in [0, 1]")
        if p in (0, 1):
            return 0.0
        return -(p * log2(p) + (1-p) * log2(1-p))

    def score(self, item: Experiment) -> float:
        item.validate()
        information_value = item.impact * item.uncertainty_bits * (0.25 + self.entropy(item.success_probability))
        return information_value / ((1 + self.cost_weight * item.estimated_cost) *
                                     (1 + self.risk_weight * item.risk))

    def rank(self, experiments: list[Experiment], limit: int = 10) -> list[dict]:
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        ids = [x.experiment_id for x in experiments]
        if len(ids) != len(set(ids)):
            raise ValueError("experiment IDs must be unique")
        ordered = sorted(experiments, key=lambda x: (-self.score(x), x.experiment_id))
        return [{"rank": i+1, "experiment_id": x.experiment_id,
                 "hypothesis": x.hypothesis, "score": round(self.score(x), 8)}
                for i, x in enumerate(ordered[:limit])]


@dataclass(frozen=True)
class EvaluationPolicy:
    minimum_samples: int = 8
    minimum_relative_gain: float = 0.01
    z_value: float = 1.96

    def __post_init__(self):
        if self.minimum_samples < 2 or self.minimum_relative_gain < 0 or self.z_value <= 0:
            raise ValueError("invalid evaluation policy")


@dataclass(frozen=True)
class EvaluationResult:
    decision: str
    sample_count: int
    mean_gain: float
    lower_confidence_bound: float
    relative_gain: float
    constraints_passed: bool
    reasons: tuple[str, ...]

    def to_dict(self):
        return asdict(self)


def evaluate_candidate(baseline: list[float], candidate: list[float], sample_ids: list[str],
                       *, used_holdout_ids: set[str] | None = None,
                       constraints: dict[str, bool] | None = None,
                       policy: EvaluationPolicy = EvaluationPolicy(),
                       lower_is_better: bool = True) -> EvaluationResult:
    """Evaluate paired scores on fresh holdout IDs; no promotion/deployment occurs."""
    used_holdout_ids = used_holdout_ids or set()
    constraints = constraints or {}
    if len(baseline) != len(candidate) or len(sample_ids) != len(baseline):
        raise ValueError("paired scores and one sample ID per pair are required")
    if len(sample_ids) < policy.minimum_samples:
        raise ValueError(f"at least {policy.minimum_samples} samples are required")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample IDs must be unique")
    if set(sample_ids) & used_holdout_ids:
        raise ValueError("holdout sample reuse detected")
    if not constraints or not all(isinstance(v, bool) for v in constraints.values()):
        raise ValueError("explicit Boolean constraints are required")
    values = baseline + candidate
    if not all(isinstance(x, (int, float)) and x == x and abs(x) != float("inf") for x in values):
        raise ValueError("scores must be finite numbers")
    direction = 1 if lower_is_better else -1
    gains = [direction * (b-c) for b, c in zip(baseline, candidate)]
    avg = mean(gains)
    se = stdev(gains) / sqrt(len(gains))
    lower = avg - policy.z_value * se
    relative = avg / max(abs(mean(baseline)), 1e-12)
    constraints_ok = all(constraints.values())
    reasons = []
    if lower <= 0: reasons.append("confidence_bound_not_positive")
    if relative < policy.minimum_relative_gain: reasons.append("minimum_relative_gain_not_met")
    if not constraints_ok: reasons.append("constraint_failed")
    return EvaluationResult("eligible_for_human_review" if not reasons else "rejected",
                            len(gains), avg, lower, relative, constraints_ok, tuple(reasons))


GENESIS = "0" * 64


class HashChainJournal:
    """Append-only tamper-evident JSONL journal; invalid chains become read-only."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _canonical(value: dict) -> bytes:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

    def verify(self) -> dict:
        previous, count = GENESIS, 0
        if not self.path.exists():
            return {"ok": True, "records": 0, "head": GENESIS}
        for count, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                return {"ok": False, "records": count, "error": f"invalid JSON at line {count}"}
            digest = record.get("hash")
            body = {k: v for k, v in record.items() if k != "hash"}
            if body.get("previous_hash") != previous:
                return {"ok": False, "records": count, "error": f"chain break at line {count}"}
            expected = sha256(self._canonical(body)).hexdigest()
            if digest != expected:
                return {"ok": False, "records": count, "error": f"hash mismatch at line {count}"}
            previous = digest
        return {"ok": True, "records": count, "head": previous}

    def append(self, event: dict) -> dict:
        if not isinstance(event, dict) or not event:
            raise ValueError("event must be a non-empty dictionary")
        status = self.verify()
        if not status["ok"]:
            raise RuntimeError("journal integrity failure; refusing append")
        body = {**event, "previous_hash": status["head"]}
        digest = sha256(self._canonical(body)).hexdigest()
        record = {**body, "hash": digest}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(self._canonical(record).decode() + "\\n")
            stream.flush()
            os.fsync(stream.fileno())
        return record
