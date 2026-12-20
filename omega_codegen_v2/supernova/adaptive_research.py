"""SUPERNOVA Iteration 5: adaptive research planning and durable strategy learning.

This module ranks experiments and strategies; it never edits evaluator policy,
executes generated code, or promotes a candidate. Execution and approval remain
in the existing OMEGA sandbox and human-review workflow.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence


class ResearchError(ValueError):
    """Invalid or inconsistent research evidence."""


@dataclass(frozen=True)
class Hypothesis:
    hypothesis_id: str
    statement: str
    predicted_metric: str
    expected_effect: float
    uncertainty: float
    impact: float
    estimated_cost: float
    risk: float = 0.0
    prerequisites: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.hypothesis_id.strip() or not self.statement.strip():
            raise ResearchError("hypothesis id and statement are required")
        if not self.predicted_metric.strip():
            raise ResearchError("predicted_metric is required")
        for name in ("expected_effect", "uncertainty", "impact", "estimated_cost", "risk"):
            if not math.isfinite(getattr(self, name)):
                raise ResearchError(f"{name} must be finite")
        if not 0 <= self.uncertainty <= 1:
            raise ResearchError("uncertainty must be in [0, 1]")
        if self.impact < 0 or self.estimated_cost <= 0 or not 0 <= self.risk <= 1:
            raise ResearchError("impact >= 0, cost > 0 and risk in [0, 1] required")


@dataclass(frozen=True)
class ExperimentPlan:
    hypothesis_id: str
    priority: float
    expected_effect: float
    estimated_cost: float
    rationale: str


class ExperimentPlanner:
    """Transparent expected-information-value heuristic, not Bayesian EIG."""
    def score(self, h: Hypothesis) -> float:
        h.validate()
        value = h.uncertainty * h.impact * (1.0 + abs(h.expected_effect))
        return value * (1.0 - h.risk) / h.estimated_cost

    def plan(self, hypotheses: Iterable[Hypothesis], limit: int = 5) -> list[ExperimentPlan]:
        if limit < 1:
            raise ResearchError("limit must be positive")
        items = list(hypotheses)
        ids = [h.hypothesis_id for h in items]
        if len(ids) != len(set(ids)):
            raise ResearchError("hypothesis IDs must be unique")
        ranked = sorted(items, key=lambda h: (-self.score(h), h.hypothesis_id))[:limit]
        return [ExperimentPlan(h.hypothesis_id, self.score(h), h.expected_effect,
                              h.estimated_cost,
                              "uncertainty × impact × (1 + |effect|) × (1-risk) / cost")
                for h in ranked]


class StrategySelector:
    """Persistent UCB1 selector with bounded strategy names and explicit rewards."""
    def __init__(self, strategies: Sequence[str], state: Mapping | None = None):
        cleaned = tuple(dict.fromkeys(s.strip() for s in strategies if s.strip()))
        if not cleaned:
            raise ResearchError("at least one strategy is required")
        self.strategies = cleaned
        self.counts = {s: 0 for s in cleaned}
        self.reward_sums = {s: 0.0 for s in cleaned}
        if state:
            if set(state.get("counts", {})) != set(cleaned) or set(state.get("reward_sums", {})) != set(cleaned):
                raise ResearchError("strategy state does not match configured strategies")
            self.counts = {s: int(state["counts"][s]) for s in cleaned}
            self.reward_sums = {s: float(state["reward_sums"][s]) for s in cleaned}
            if any(v < 0 for v in self.counts.values()) or any(not math.isfinite(v) or not 0 <= v <= self.counts[s] for s, v in self.reward_sums.items()):
                raise ResearchError("invalid strategy statistics")

    def select(self) -> str:
        for strategy in self.strategies:
            if self.counts[strategy] == 0:
                return strategy
        total = sum(self.counts.values())
        return max(self.strategies, key=lambda s: (
            self.reward_sums[s] / self.counts[s] + math.sqrt(2 * math.log(total) / self.counts[s]),
            s))

    def update(self, strategy: str, reward: float) -> None:
        if strategy not in self.counts:
            raise ResearchError("unknown strategy")
        if not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ResearchError("reward must be finite and in [0, 1]")
        self.counts[strategy] += 1
        self.reward_sums[strategy] += reward

    def export_state(self) -> dict:
        return {"strategies": list(self.strategies), "counts": dict(self.counts),
                "reward_sums": dict(self.reward_sums)}


_TOKEN = re.compile(r"[a-z][a-z0-9_]{2,}")

def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


class FailureClusterer:
    """Deterministic Jaccard clustering of failure summaries."""
    def __init__(self, threshold: float = 0.35):
        if not 0 <= threshold <= 1:
            raise ResearchError("threshold must be in [0, 1]")
        self.threshold = threshold

    @staticmethod
    def similarity(a: str, b: str) -> float:
        left, right = _tokens(a), _tokens(b)
        return len(left & right) / len(left | right) if left or right else 1.0

    def cluster(self, failures: Sequence[Mapping[str, str]]) -> list[list[str]]:
        clusters: list[list[tuple[str, str]]] = []
        seen: set[str] = set()
        for item in failures:
            fid, summary = item.get("failure_id", ""), item.get("summary", "")
            if not fid or not summary or fid in seen:
                raise ResearchError("each failure needs a unique id and summary")
            seen.add(fid)
            best, best_score = None, -1.0
            for i, cluster in enumerate(clusters):
                score = max(self.similarity(summary, old) for _, old in cluster)
                if score > best_score:
                    best, best_score = i, score
            if best is not None and best_score >= self.threshold:
                clusters[best].append((fid, summary))
            else:
                clusters.append([(fid, summary)])
        return [[fid for fid, _ in c] for c in clusters]


class EvidenceLedger:
    """SHA-256 chained JSONL ledger plus an independent tail checkpoint."""
    ZERO = "0" * 64

    def __init__(self, journal: str | Path):
        self.path = Path(journal)
        self.head_path = self.path.with_suffix(self.path.suffix + ".head")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.verify()

    @staticmethod
    def _canonical(value: Mapping) -> bytes:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

    def verify(self) -> dict:
        prev, count = self.ZERO, 0
        if self.path.exists():
            for line_no, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                try:
                    record = json.loads(line)
                    digest = record.pop("hash")
                except Exception as exc:
                    raise ResearchError(f"invalid ledger record {line_no}") from exc
                if record.get("prev_hash") != prev or hashlib.sha256(self._canonical(record)).hexdigest() != digest:
                    raise ResearchError(f"ledger integrity failure at record {line_no}")
                prev, count = digest, count + 1
        expected = {"count": count, "head": prev}
        if self.head_path.exists():
            try:
                saved = json.loads(self.head_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ResearchError("invalid ledger head checkpoint") from exc
            if saved != expected:
                raise ResearchError("ledger head checkpoint mismatch (including tail deletion)")
        elif count:
            raise ResearchError("ledger head checkpoint missing")
        return expected

    def append(self, event_type: str, payload: Mapping) -> dict:
        if not event_type.strip():
            raise ResearchError("event_type is required")
        head = self.verify()
        body = {"seq": head["count"] + 1, "event_type": event_type,
                "payload": dict(payload), "prev_hash": head["head"]}
        digest = hashlib.sha256(self._canonical(body)).hexdigest()
        record = {**body, "hash": digest}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()
        temp = self.head_path.with_suffix(self.head_path.suffix + ".tmp")
        temp.write_text(json.dumps({"count": body["seq"], "head": digest}) + "\n", encoding="utf-8")
        temp.replace(self.head_path)
        return record


def validate_holdout(sample_ids: Sequence[str], training_ids: Sequence[str],
                     previously_used: Sequence[str] = ()) -> None:
    if not sample_ids or any(not isinstance(x, str) or not x for x in sample_ids):
        raise ResearchError("holdout sample IDs must be non-empty strings")
    if len(sample_ids) != len(set(sample_ids)):
        raise ResearchError("holdout sample IDs must be unique")
    if set(sample_ids) & set(training_ids):
        raise ResearchError("holdout overlaps training data")
    if set(sample_ids) & set(previously_used):
        raise ResearchError("holdout samples have already been consumed")


def compare_revisions(previous: Mapping[str, bool], current: Mapping[str, bool]) -> dict:
    """Compare shared benchmark tasks; new tasks are not counted as recoveries."""
    shared = set(previous) & set(current)
    regressions = sorted(k for k in shared if previous[k] and not current[k])
    recoveries = sorted(k for k in shared if not previous[k] and current[k])
    retained = sorted(k for k in shared if previous[k] and current[k])
    new_tasks = sorted(set(current) - set(previous))
    removed_tasks = sorted(set(previous) - set(current))
    return {"shared_count": len(shared), "regressions": regressions,
            "recoveries": recoveries, "retained": retained,
            "new_tasks": new_tasks, "removed_tasks": removed_tasks,
            "shared_pass_rate": (sum(bool(current[k]) for k in shared) / len(shared)) if shared else None}
