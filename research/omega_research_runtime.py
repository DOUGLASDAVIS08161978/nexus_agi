"""Safe research orchestration primitives for GENESISMIND OMEGA.

This module records research tasks and candidate metadata. It deliberately does
not execute candidate code, grant host access, or deploy changes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class CapabilityGrant:
    """Explicit capabilities for a run; empty by default."""
    capabilities: tuple[str, ...] = ()

    def allows(self, capability: str) -> bool:
        return capability in self.capabilities


@dataclass(frozen=True)
class ResearchTask:
    task_id: str
    title: str
    hypothesis: str
    created_at: str
    grant: CapabilityGrant = CapabilityGrant()


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    parent_id: str | None
    patch_text: str
    rationale: str
    created_at: str
    patch_sha256: str

    @classmethod
    def create(
        cls, candidate_id: str, parent_id: str | None,
        patch_text: str, rationale: str,
    ) -> "Candidate":
        digest = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()
        return cls(candidate_id, parent_id, patch_text, rationale, utc_now(), digest)


@dataclass(frozen=True)
class Evaluation:
    candidate_id: str
    baseline_metric: float
    candidate_metric: float
    metric_name: str
    passed_checks: tuple[str, ...]
    failed_checks: tuple[str, ...]
    evaluated_at: str

    @property
    def improved(self) -> bool:
        # Metrics are assumed to be loss-like: lower is better.
        return (
            self.candidate_metric < self.baseline_metric
            and not self.failed_checks
        )


class ResearchJournal:
    """SQLite event journal; records are append-only through this API."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def append(self, event_type: str, entity_id: str, payload: dict[str, Any]) -> int:
        if not event_type.strip() or not entity_id.strip():
            raise ValueError("event_type and entity_id must be non-empty")
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO events(event_type, entity_id, payload_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (event_type, entity_id, serialized, utc_now()),
            )
            return int(cursor.lastrowid)

    def list_events(self, entity_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as db:
            if entity_id is None:
                rows = db.execute(
                    "SELECT sequence,event_type,entity_id,payload_json,created_at "
                    "FROM events ORDER BY sequence"
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT sequence,event_type,entity_id,payload_json,created_at "
                    "FROM events WHERE entity_id=? ORDER BY sequence",
                    (entity_id,),
                ).fetchall()
        return [
            {
                "sequence": row[0], "event_type": row[1], "entity_id": row[2],
                "payload": json.loads(row[3]), "created_at": row[4],
            }
            for row in rows
        ]


class CandidateArchive:
    """Stores candidate lineage and evaluation records, never executes patches."""

    def __init__(self, journal: ResearchJournal):
        self.journal = journal

    def add_candidate(self, candidate: Candidate) -> int:
        if candidate.patch_sha256 != hashlib.sha256(
            candidate.patch_text.encode("utf-8")
        ).hexdigest():
            raise ValueError("candidate patch hash does not match patch content")
        return self.journal.append("candidate_proposed", candidate.candidate_id, asdict(candidate))

    def add_evaluation(self, evaluation: Evaluation) -> int:
        return self.journal.append("candidate_evaluated", evaluation.candidate_id, {
            **asdict(evaluation), "improved": evaluation.improved,
        })


def deployment_eligible(evaluation: Evaluation, approved_by_human: bool) -> bool:
    """Passing metrics are insufficient: explicit human approval is mandatory."""
    return evaluation.improved and approved_by_human
