"""Bounded ARIA-inspired integration for the adaptive optimization system.

This module reimplements selected data and workflow concepts from the supplied
ARIA source in Python. It does not execute that source, create executable tools,
run shell commands, or apply proposed code changes.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from threading import RLock
from typing import Any
import uuid
from functools import wraps

from .benchmark_adaptive_optimizer import benchmark_cases
from .metacognitive_optimizer import MetacognitiveOptimizer


_GENESIS_HASH = "GENESIS"
_MAX_JOURNAL_ENTRIES = 20_000
_MAX_TEXT_LENGTH = 2_000
_MAX_BENCHMARK_BUDGET = 250
_ERASURE_CONFIRMATION = "FORGET ARIA AND ADAPTIVE MEMORY"


def _serialized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapped


def _text(value: object, field: str, *, limit: int = _MAX_TEXT_LENGTH) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value.strip()) > limit
        or any(ord(character) < 32 and character not in "\t\n" for character in value)
    ):
        raise ValueError(f"{field} must be 1-{limit} printable characters")
    return value.strip()


def _bounded_number(value: object, field: str, low: float, high: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"{field} must be a finite number from {low} to {high}")
    return float(value)


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("value must be finite JSON data") from error


class SQLiteARIAStore:
    """Local SQLite state for missions, evidence, proposals, and audit events."""

    def __init__(self, path: str | Path) -> None:
        if not isinstance(path, (str, Path)) or not str(path):
            raise ValueError("ARIA state path must be a non-empty path")
        self._lock = RLock()
        self._connection = sqlite3.connect(str(path), check_same_thread=False)
        self._connection.execute("PRAGMA foreign_keys = ON")
        with self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS aria_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS aria_missions (
                    id TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    priority INTEGER NOT NULL CHECK (priority BETWEEN 1 AND 5),
                    status TEXT NOT NULL CHECK (
                        status IN ('active', 'paused', 'completed', 'cancelled')
                    ),
                    progress REAL NOT NULL CHECK (progress BETWEEN 0 AND 100),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS aria_milestones (
                    id TEXT PRIMARY KEY,
                    mission_id TEXT NOT NULL REFERENCES aria_missions(id)
                        ON DELETE CASCADE,
                    description TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0
                        CHECK (completed IN (0, 1)),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS aria_hypotheses (
                    id TEXT PRIMARY KEY,
                    statement TEXT NOT NULL,
                    prior_confidence REAL NOT NULL
                        CHECK (prior_confidence BETWEEN 0 AND 1),
                    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
                    status TEXT NOT NULL CHECK (
                        status IN ('untested', 'open', 'supported', 'weakened')
                    ),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS aria_evidence (
                    id TEXT PRIMARY KEY,
                    hypothesis_id TEXT NOT NULL REFERENCES aria_hypotheses(id)
                        ON DELETE CASCADE,
                    statement TEXT NOT NULL,
                    supports INTEGER NOT NULL CHECK (supports IN (0, 1)),
                    weight REAL NOT NULL CHECK (weight BETWEEN 0 AND 1),
                    source TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS aria_evidence_hypothesis_id
                    ON aria_evidence(hypothesis_id, recorded_at);
                CREATE TABLE IF NOT EXISTS aria_journal (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    event TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS aria_tool_proposals (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('pending', 'approved', 'rejected')
                    ),
                    result_json TEXT,
                    approver TEXT,
                    proposed_at TEXT NOT NULL,
                    resolved_at TEXT
                );
                CREATE TABLE IF NOT EXISTS aria_change_proposals (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    diff_text TEXT NOT NULL,
                    diff_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN (
                            'pending',
                            'approved_for_manual_review',
                            'rejected'
                        )
                    ),
                    reviewer TEXT,
                    review_note TEXT,
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS aria_commitments (
                    id TEXT PRIMARY KEY,
                    promiser TEXT NOT NULL,
                    promisee TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    context TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('pending', 'kept', 'broken', 'cancelled')
                    ),
                    evidence TEXT,
                    reason TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );
                CREATE TABLE IF NOT EXISTS aria_notes (
                    id TEXT PRIMARY KEY,
                    author TEXT NOT NULL,
                    category TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    read_at TEXT,
                    read_by TEXT
                );
                CREATE TABLE IF NOT EXISTS aria_session_handoffs (
                    id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    note_id TEXT REFERENCES aria_notes(id) ON DELETE SET NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._connection.execute(
                "INSERT OR IGNORE INTO aria_metadata(key, value) "
                "VALUES ('schema_version', '1')"
            )
            version = self._connection.execute(
                "SELECT value FROM aria_metadata WHERE key = 'schema_version'"
            ).fetchone()[0]
            if version != "1":
                raise ValueError(f"unsupported ARIA integration schema: {version}")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="microseconds")

    def _record_event(self, event: str, details: dict[str, object]) -> dict[str, object]:
        if not isinstance(details, dict):
            raise ValueError("journal details must be a mapping")
        details_json = _canonical_json(details)
        if len(details_json) > 20_000:
            raise ValueError("journal details exceed the 20000-character limit")
        count = self._connection.execute(
            "SELECT COUNT(*) FROM aria_journal"
        ).fetchone()[0]
        if count >= _MAX_JOURNAL_ENTRIES:
            raise OverflowError(
                "ARIA journal limit reached; export and clear it before adding entries"
            )
        previous = self._connection.execute(
            "SELECT entry_hash FROM aria_journal ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        previous_hash = previous[0] if previous else _GENESIS_HASH
        recorded_at = self._now()
        body = {
            "recorded_at": recorded_at,
            "event": event,
            "details": json.loads(details_json),
            "previous_hash": previous_hash,
        }
        entry_hash = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
        cursor = self._connection.execute(
            """
            INSERT INTO aria_journal(
                recorded_at, event, details_json, previous_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (recorded_at, event, details_json, previous_hash, entry_hash),
        )
        return {
            "sequence": cursor.lastrowid,
            **body,
            "entry_hash": entry_hash,
        }

    @_serialized
    def record_event(
        self, event: str, details: dict[str, object]
    ) -> dict[str, object]:
        event = _text(event, "event name", limit=80)
        with self._connection:
            return self._record_event(event, details)

    @_serialized
    def create_mission(self, description: str, priority: int = 2) -> dict[str, object]:
        description = _text(description, "mission description", limit=500)
        if isinstance(priority, bool) or not isinstance(priority, int) or not 1 <= priority <= 5:
            raise ValueError("priority must be an integer from 1 to 5")
        mission_id = uuid.uuid4().hex
        timestamp = self._now()
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO aria_missions(
                    id, description, priority, status, progress, created_at, updated_at
                ) VALUES (?, ?, ?, 'active', 0, ?, ?)
                """,
                (mission_id, description, priority, timestamp, timestamp),
            )
            self._record_event(
                "mission_created",
                {"mission_id": mission_id, "priority": priority},
            )
        return self.get_mission(mission_id)

    @_serialized
    def get_mission(self, mission_id: str) -> dict[str, object]:
        mission_id = _text(mission_id, "mission_id", limit=64)
        row = self._connection.execute(
            """
            SELECT id, description, priority, status, progress, created_at, updated_at
            FROM aria_missions WHERE id = ?
            """,
            (mission_id,),
        ).fetchone()
        if row is None:
            raise ValueError("mission not found")
        milestones = self._connection.execute(
            """
            SELECT id, description, completed, created_at
            FROM aria_milestones WHERE mission_id = ? ORDER BY created_at, id
            """,
            (mission_id,),
        ).fetchall()
        return {
            "id": row[0],
            "description": row[1],
            "priority": row[2],
            "status": row[3],
            "progress": row[4],
            "created_at": row[5],
            "updated_at": row[6],
            "milestones": [
                {
                    "id": item[0],
                    "description": item[1],
                    "completed": bool(item[2]),
                    "created_at": item[3],
                }
                for item in milestones
            ],
        }

    @_serialized
    def update_mission(
        self,
        mission_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
    ) -> dict[str, object]:
        mission_id = _text(mission_id, "mission_id", limit=64)
        if status is None and progress is None:
            raise ValueError("provide a status or progress update")
        if status is not None and (
            not isinstance(status, str)
            or status not in {
            "active",
            "paused",
            "completed",
            "cancelled",
            }
        ):
            raise ValueError("status must be active, paused, completed, or cancelled")
        if progress is not None:
            progress = _bounded_number(progress, "progress", 0, 100)
        with self._connection:
            current = self._connection.execute(
                "SELECT id FROM aria_missions WHERE id = ?",
                (mission_id,),
            ).fetchone()
            if current is None:
                raise ValueError("mission not found")
            if status is not None and progress is not None:
                self._connection.execute(
                    "UPDATE aria_missions SET status = ?, progress = ?, "
                    "updated_at = ? WHERE id = ?",
                    (status, progress, self._now(), mission_id),
                )
            elif status is not None:
                self._connection.execute(
                    "UPDATE aria_missions SET status = ?, updated_at = ? WHERE id = ?",
                    (status, self._now(), mission_id),
                )
            else:
                self._connection.execute(
                    "UPDATE aria_missions SET progress = ?, updated_at = ? WHERE id = ?",
                    (progress, self._now(), mission_id),
                )
            self._record_event(
                "mission_updated",
                {"mission_id": mission_id, "status": status, "progress": progress},
            )
        return self.get_mission(mission_id)

    @_serialized
    def add_milestone(self, mission_id: str, description: str) -> dict[str, object]:
        mission_id = _text(mission_id, "mission_id", limit=64)
        description = _text(description, "milestone description", limit=500)
        milestone_id = uuid.uuid4().hex
        timestamp = self._now()
        with self._connection:
            exists = self._connection.execute(
                "SELECT 1 FROM aria_missions WHERE id = ?", (mission_id,)
            ).fetchone()
            if exists is None:
                raise ValueError("mission not found")
            self._connection.execute(
                """
                INSERT INTO aria_milestones(
                    id, mission_id, description, completed, created_at
                ) VALUES (?, ?, ?, 0, ?)
                """,
                (milestone_id, mission_id, description, timestamp),
            )
            self._record_event(
                "milestone_created",
                {"mission_id": mission_id, "milestone_id": milestone_id},
            )
        return self.get_mission(mission_id)

    @_serialized
    def complete_milestone(
        self, mission_id: str, milestone_id: str
    ) -> dict[str, object]:
        mission_id = _text(mission_id, "mission_id", limit=64)
        milestone_id = _text(milestone_id, "milestone_id", limit=64)
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE aria_milestones SET completed = 1
                WHERE id = ? AND mission_id = ? AND completed = 0
                """,
                (milestone_id, mission_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("incomplete milestone not found")
            self._record_event(
                "milestone_completed",
                {"mission_id": mission_id, "milestone_id": milestone_id},
            )
        return self.get_mission(mission_id)

    @_serialized
    def list_missions(self, *, status: str = "all", limit: int = 100) -> list[dict[str, object]]:
        if not isinstance(status, str) or status not in {
            "active",
            "paused",
            "completed",
            "cancelled",
            "all",
        }:
            raise ValueError("invalid mission status filter")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        if status == "all":
            rows = self._connection.execute(
                "SELECT id FROM aria_missions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT id FROM aria_missions WHERE status = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        return [self.get_mission(row[0]) for row in rows]

    @_serialized
    def create_hypothesis(
        self, statement: str, prior_confidence: float = 0.5
    ) -> dict[str, object]:
        statement = _text(statement, "hypothesis", limit=1000)
        prior_confidence = _bounded_number(
            prior_confidence, "prior_confidence", 0, 1
        )
        hypothesis_id = uuid.uuid4().hex
        timestamp = self._now()
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO aria_hypotheses(
                    id, statement, prior_confidence, confidence, status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'untested', ?, ?)
                """,
                (
                    hypothesis_id,
                    statement,
                    prior_confidence,
                    prior_confidence,
                    timestamp,
                    timestamp,
                ),
            )
            self._record_event(
                "hypothesis_created",
                {"hypothesis_id": hypothesis_id},
            )
        return self.get_hypothesis(hypothesis_id)

    @_serialized
    def add_evidence(
        self,
        hypothesis_id: str,
        statement: str,
        *,
        supports: bool,
        weight: float,
        source: str,
    ) -> dict[str, object]:
        hypothesis_id = _text(hypothesis_id, "hypothesis_id", limit=64)
        statement = _text(statement, "evidence statement", limit=1000)
        source = _text(source, "evidence source", limit=300)
        if not isinstance(supports, bool):
            raise ValueError("supports must be a boolean")
        weight = _bounded_number(weight, "weight", 0, 1)
        evidence_id = uuid.uuid4().hex
        timestamp = self._now()
        with self._connection:
            hypothesis = self._connection.execute(
                "SELECT prior_confidence FROM aria_hypotheses WHERE id = ?",
                (hypothesis_id,),
            ).fetchone()
            if hypothesis is None:
                raise ValueError("hypothesis not found")
            old_weights = self._connection.execute(
                """
                SELECT supports, weight FROM aria_evidence
                WHERE hypothesis_id = ?
                """,
                (hypothesis_id,),
            ).fetchall()
            support_weight = sum(item[1] for item in old_weights if item[0])
            counter_weight = sum(item[1] for item in old_weights if not item[0])
            if supports:
                support_weight += weight
            else:
                counter_weight += weight
            prior_mass = 2.0
            confidence = (
                prior_mass * hypothesis[0] + support_weight
            ) / (prior_mass + support_weight + counter_weight)
            status = (
                "supported"
                if confidence >= 0.8
                else "weakened"
                if confidence <= 0.2
                else "open"
            )
            self._connection.execute(
                """
                INSERT INTO aria_evidence(
                    id, hypothesis_id, statement, supports, weight, source, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evidence_id,
                    hypothesis_id,
                    statement,
                    int(supports),
                    weight,
                    source,
                    timestamp,
                ),
            )
            self._connection.execute(
                "UPDATE aria_hypotheses SET confidence = ?, status = ?, "
                "updated_at = ? WHERE id = ?",
                (confidence, status, timestamp, hypothesis_id),
            )
            self._record_event(
                "hypothesis_evidence_added",
                {
                    "hypothesis_id": hypothesis_id,
                    "evidence_id": evidence_id,
                    "supports": supports,
                    "weight": weight,
                    "source": source,
                },
            )
        return self.get_hypothesis(hypothesis_id)

    @_serialized
    def get_hypothesis(self, hypothesis_id: str) -> dict[str, object]:
        hypothesis_id = _text(hypothesis_id, "hypothesis_id", limit=64)
        row = self._connection.execute(
            """
            SELECT id, statement, prior_confidence, confidence, status,
                created_at, updated_at
            FROM aria_hypotheses WHERE id = ?
            """,
            (hypothesis_id,),
        ).fetchone()
        if row is None:
            raise ValueError("hypothesis not found")
        evidence = self._connection.execute(
            """
            SELECT id, statement, supports, weight, source, recorded_at
            FROM aria_evidence WHERE hypothesis_id = ?
            ORDER BY recorded_at, id
            """,
            (hypothesis_id,),
        ).fetchall()
        return {
            "id": row[0],
            "statement": row[1],
            "prior_confidence": row[2],
            "confidence": row[3],
            "status": row[4],
            "created_at": row[5],
            "updated_at": row[6],
            "evidence": [
                {
                    "id": item[0],
                    "statement": item[1],
                    "supports": bool(item[2]),
                    "weight": item[3],
                    "source": item[4],
                    "recorded_at": item[5],
                }
                for item in evidence
            ],
            "confidence_note": (
                "Heuristic weighted evidence summary with a two-observation prior; "
                "not a calibrated probability."
            ),
        }

    @_serialized
    def list_hypotheses(self, *, limit: int = 100) -> list[dict[str, object]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        rows = self._connection.execute(
            "SELECT id FROM aria_hypotheses ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self.get_hypothesis(row[0]) for row in rows]

    @_serialized
    def create_change_proposal(
        self, name: str, rationale: str, diff_text: str
    ) -> dict[str, object]:
        name = _text(name, "proposal name", limit=100)
        rationale = _text(rationale, "proposal rationale", limit=2000)
        if (
            not isinstance(diff_text, str)
            or not diff_text.strip()
            or len(diff_text) > 16_000
        ):
            raise ValueError("diff_text must be 1-16000 characters")
        proposal_id = uuid.uuid4().hex
        timestamp = self._now()
        diff_hash = hashlib.sha256(diff_text.encode("utf-8")).hexdigest()
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO aria_change_proposals(
                    id, name, rationale, diff_text, diff_hash, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (proposal_id, name, rationale, diff_text, diff_hash, timestamp),
            )
            self._record_event(
                "change_proposal_created",
                {"proposal_id": proposal_id, "diff_hash": diff_hash},
            )
        return self.get_change_proposal(proposal_id)

    @_serialized
    def get_change_proposal(self, proposal_id: str) -> dict[str, object]:
        proposal_id = _text(proposal_id, "proposal_id", limit=64)
        row = self._connection.execute(
            """
            SELECT id, name, rationale, diff_text, diff_hash, status,
                reviewer, review_note, created_at, reviewed_at
            FROM aria_change_proposals WHERE id = ?
            """,
            (proposal_id,),
        ).fetchone()
        if row is None:
            raise ValueError("change proposal not found")
        return {
            "id": row[0],
            "name": row[1],
            "rationale": row[2],
            "diff_text": row[3],
            "diff_hash": row[4],
            "status": row[5],
            "reviewer": row[6],
            "review_note": row[7],
            "created_at": row[8],
            "reviewed_at": row[9],
            "execution": "not applied; manual integration is required",
        }

    @_serialized
    def review_change_proposal(
        self,
        proposal_id: str,
        *,
        approve_for_manual_review: bool,
        reviewer: str,
        note: str,
    ) -> dict[str, object]:
        proposal_id = _text(proposal_id, "proposal_id", limit=64)
        reviewer = _text(reviewer, "reviewer", limit=100)
        note = _text(note, "review note", limit=1000)
        if not isinstance(approve_for_manual_review, bool):
            raise ValueError("approve_for_manual_review must be a boolean")
        status = (
            "approved_for_manual_review"
            if approve_for_manual_review
            else "rejected"
        )
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE aria_change_proposals
                SET status = ?, reviewer = ?, review_note = ?, reviewed_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (status, reviewer, note, self._now(), proposal_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("pending change proposal not found")
            self._record_event(
                "change_proposal_reviewed",
                {
                    "proposal_id": proposal_id,
                    "status": status,
                    "reviewer": reviewer,
                },
            )
        return self.get_change_proposal(proposal_id)

    @_serialized
    def create_tool_proposal(
        self, name: str, arguments: dict[str, object]
    ) -> dict[str, object]:
        name = _text(name, "tool name", limit=80)
        arguments_json = _canonical_json(arguments)
        if len(arguments_json) > 8_000:
            raise ValueError("tool arguments exceed the 8000-character limit")
        proposal_id = uuid.uuid4().hex
        timestamp = self._now()
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO aria_tool_proposals(
                    id, name, arguments_json, status, proposed_at
                ) VALUES (?, ?, ?, 'pending', ?)
                """,
                (proposal_id, name, arguments_json, timestamp),
            )
            self._record_event(
                "tool_action_proposed",
                {"proposal_id": proposal_id, "name": name},
            )
        return self.get_tool_proposal(proposal_id)

    @_serialized
    def get_tool_proposal(self, proposal_id: str) -> dict[str, object]:
        proposal_id = _text(proposal_id, "proposal_id", limit=64)
        row = self._connection.execute(
            """
            SELECT id, name, arguments_json, status, result_json, approver,
                proposed_at, resolved_at
            FROM aria_tool_proposals WHERE id = ?
            """,
            (proposal_id,),
        ).fetchone()
        if row is None:
            raise ValueError("tool proposal not found")
        return {
            "id": row[0],
            "name": row[1],
            "arguments": json.loads(row[2]),
            "status": row[3],
            "result": json.loads(row[4]) if row[4] else None,
            "approver": row[5],
            "proposed_at": row[6],
            "resolved_at": row[7],
        }

    @_serialized
    def resolve_tool_proposal(
        self,
        proposal_id: str,
        *,
        status: str,
        approver: str,
        result: object = None,
    ) -> dict[str, object]:
        proposal_id = _text(proposal_id, "proposal_id", limit=64)
        approver = _text(approver, "approver", limit=100)
        if status not in {"approved", "rejected"}:
            raise ValueError("status must be approved or rejected")
        result_json = _canonical_json(result) if result is not None else None
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE aria_tool_proposals
                SET status = ?, result_json = ?, approver = ?, resolved_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (status, result_json, approver, self._now(), proposal_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("pending tool proposal not found")
            self._record_event(
                "tool_proposal_resolved",
                {"proposal_id": proposal_id, "status": status, "approver": approver},
            )
        return self.get_tool_proposal(proposal_id)

    @_serialized
    def list_tool_proposals(self, *, status: str = "pending") -> list[dict[str, object]]:
        if not isinstance(status, str) or status not in {
            "pending",
            "approved",
            "rejected",
            "all",
        }:
            raise ValueError("invalid tool proposal status")
        if status == "all":
            rows = self._connection.execute(
                "SELECT id FROM aria_tool_proposals ORDER BY proposed_at DESC"
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT id FROM aria_tool_proposals WHERE status = ? "
                "ORDER BY proposed_at DESC",
                (status,),
            ).fetchall()
        return [self.get_tool_proposal(row[0]) for row in rows]

    @_serialized
    def create_commitment(
        self,
        promiser: str,
        promisee: str,
        statement: str,
        context: str = "",
    ) -> dict[str, object]:
        promiser = _text(promiser, "promiser", limit=100)
        promisee = _text(promisee, "promisee", limit=100)
        statement = _text(statement, "commitment", limit=1000)
        if not isinstance(context, str) or len(context) > 500:
            raise ValueError("context must be a string no longer than 500 characters")
        commitment_id = uuid.uuid4().hex
        timestamp = self._now()
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO aria_commitments(
                    id, promiser, promisee, statement, context, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (commitment_id, promiser, promisee, statement, context, timestamp),
            )
            self._record_event(
                "commitment_created",
                {"commitment_id": commitment_id, "promiser": promiser},
            )
        return self.get_commitment(commitment_id)

    @_serialized
    def get_commitment(self, commitment_id: str) -> dict[str, object]:
        commitment_id = _text(commitment_id, "commitment_id", limit=64)
        row = self._connection.execute(
            """
            SELECT id, promiser, promisee, statement, context, status,
                evidence, reason, created_at, resolved_at
            FROM aria_commitments WHERE id = ?
            """,
            (commitment_id,),
        ).fetchone()
        if row is None:
            raise ValueError("commitment not found")
        return {
            "id": row[0],
            "promiser": row[1],
            "promisee": row[2],
            "statement": row[3],
            "context": row[4],
            "status": row[5],
            "evidence": row[6],
            "reason": row[7],
            "created_at": row[8],
            "resolved_at": row[9],
        }

    @_serialized
    def resolve_commitment(
        self,
        commitment_id: str,
        *,
        status: str,
        evidence: str = "",
        reason: str = "",
    ) -> dict[str, object]:
        commitment_id = _text(commitment_id, "commitment_id", limit=64)
        if not isinstance(status, str) or status not in {
            "kept",
            "broken",
            "cancelled",
        }:
            raise ValueError("status must be kept, broken, or cancelled")
        if not isinstance(evidence, str) or len(evidence) > 500:
            raise ValueError("evidence must be a string no longer than 500 characters")
        if not isinstance(reason, str) or len(reason) > 500:
            raise ValueError("reason must be a string no longer than 500 characters")
        if status == "kept" and not evidence.strip():
            raise ValueError("evidence is required to mark a commitment kept")
        if status in {"broken", "cancelled"} and not reason.strip():
            raise ValueError("reason is required to resolve this commitment")
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE aria_commitments
                SET status = ?, evidence = ?, reason = ?, resolved_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (
                    status,
                    evidence.strip() or None,
                    reason.strip() or None,
                    self._now(),
                    commitment_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("pending commitment not found")
            self._record_event(
                "commitment_resolved",
                {"commitment_id": commitment_id, "status": status},
            )
        return self.get_commitment(commitment_id)

    @_serialized
    def list_commitments(
        self, *, status: str = "pending", limit: int = 100
    ) -> list[dict[str, object]]:
        if not isinstance(status, str) or status not in {
            "pending",
            "kept",
            "broken",
            "cancelled",
            "all",
        }:
            raise ValueError("invalid commitment status")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        if status == "all":
            rows = self._connection.execute(
                "SELECT id FROM aria_commitments ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT id FROM aria_commitments WHERE status = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        return [self.get_commitment(row[0]) for row in rows]

    @_serialized
    def create_note(
        self,
        text: str,
        *,
        author: str,
        category: str = "handoff",
        consent: bool = False,
    ) -> dict[str, object]:
        if consent is not True:
            raise PermissionError("saving a note requires explicit consent")
        text = _text(text, "note", limit=1000)
        author = _text(author, "author", limit=100)
        if not isinstance(category, str) or category not in {
            "handoff",
            "reflection",
            "context",
        }:
            raise ValueError("category must be handoff, reflection, or context")
        note_id = uuid.uuid4().hex
        timestamp = self._now()
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO aria_notes(id, author, category, text, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (note_id, author, category, text, timestamp),
            )
            self._record_event(
                "note_created",
                {"note_id": note_id, "category": category},
            )
        return self.get_note(note_id)

    @_serialized
    def get_note(self, note_id: str) -> dict[str, object]:
        note_id = _text(note_id, "note_id", limit=64)
        row = self._connection.execute(
            """
            SELECT id, author, category, text, created_at, read_at, read_by
            FROM aria_notes WHERE id = ?
            """,
            (note_id,),
        ).fetchone()
        if row is None:
            raise ValueError("note not found")
        return {
            "id": row[0],
            "author": row[1],
            "category": row[2],
            "text": row[3],
            "created_at": row[4],
            "read_at": row[5],
            "read_by": row[6],
        }

    @_serialized
    def list_notes(
        self, *, unread_only: bool = True, limit: int = 20
    ) -> list[dict[str, object]]:
        if not isinstance(unread_only, bool):
            raise ValueError("unread_only must be a boolean")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        query = (
            "SELECT id FROM aria_notes WHERE read_at IS NULL "
            "ORDER BY created_at DESC LIMIT ?"
            if unread_only
            else "SELECT id FROM aria_notes ORDER BY created_at DESC LIMIT ?"
        )
        rows = self._connection.execute(query, (limit,)).fetchall()
        return [self.get_note(row[0]) for row in rows]

    @_serialized
    def mark_note_read(self, note_id: str, *, reader: str) -> dict[str, object]:
        note_id = _text(note_id, "note_id", limit=64)
        reader = _text(reader, "reader", limit=100)
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE aria_notes SET read_at = ?, read_by = ?
                WHERE id = ? AND read_at IS NULL
                """,
                (self._now(), reader, note_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("unread note not found")
            self._record_event("note_marked_read", {"note_id": note_id})
        return self.get_note(note_id)

    @_serialized
    def record_session_handoff(
        self,
        summary: str,
        *,
        author: str,
        note_for_future: str | None = None,
        consent: bool = False,
    ) -> dict[str, object]:
        if consent is not True:
            raise PermissionError("saving a session handoff requires explicit consent")
        summary = _text(summary, "session summary", limit=2000)
        author = _text(author, "author", limit=100)
        if note_for_future is not None:
            note_for_future = _text(note_for_future, "future note", limit=1000)
        handoff_id = uuid.uuid4().hex
        timestamp = self._now()
        note_id = uuid.uuid4().hex if note_for_future is not None else None
        with self._connection:
            if note_id is not None:
                self._connection.execute(
                    """
                    INSERT INTO aria_notes(id, author, category, text, created_at)
                    VALUES (?, ?, 'handoff', ?, ?)
                    """,
                    (note_id, author, note_for_future, timestamp),
                )
            self._connection.execute(
                """
                INSERT INTO aria_session_handoffs(id, summary, note_id, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (handoff_id, summary, note_id, timestamp),
            )
            self._record_event(
                "session_handoff_recorded",
                {"handoff_id": handoff_id, "note_id": note_id},
            )
        return {
            "id": handoff_id,
            "summary": summary,
            "note_id": note_id,
            "created_at": timestamp,
            "continuity_note": (
                "This is stored information for a future session, not evidence "
                "that the system experienced time between sessions."
            ),
        }

    @_serialized
    def context_snapshot(self) -> dict[str, object]:
        missions = self.list_missions(status="active", limit=20)
        hypotheses = self.list_hypotheses(limit=20)
        handoffs = self._connection.execute(
            """
            SELECT id, summary, created_at FROM aria_session_handoffs
            ORDER BY created_at DESC LIMIT 5
            """
        ).fetchall()
        return {
            "missions": missions,
            "hypotheses": hypotheses,
            "pending_commitments": self.list_commitments(status="pending", limit=20),
            "unread_notes": self.list_notes(unread_only=True, limit=20),
            "recent_handoffs": [
                {"id": row[0], "summary": row[1], "created_at": row[2]}
                for row in handoffs
            ],
            "journal_tail": self.recent_journal(limit=10),
            "handling_note": (
                "Context is user-controlled stored data. Do not send it to an "
                "external model unless the user explicitly chooses to share it."
            ),
        }

    @_serialized
    def verify_journal(self) -> dict[str, object]:
        rows = self._connection.execute(
            """
            SELECT sequence, recorded_at, event, details_json,
                previous_hash, entry_hash
            FROM aria_journal ORDER BY sequence
            """
        ).fetchall()
        previous_hash = _GENESIS_HASH
        for row in rows:
            try:
                details = json.loads(row[3])
                body = {
                    "recorded_at": row[1],
                    "event": row[2],
                    "details": details,
                    "previous_hash": previous_hash,
                }
                expected_hash = hashlib.sha256(
                    _canonical_json(body).encode("utf-8")
                ).hexdigest()
            except (TypeError, ValueError, json.JSONDecodeError):
                return {
                    "valid": False,
                    "verified_entries": row[0] - 1,
                    "invalid_sequence": row[0],
                }
            if row[4] != previous_hash or row[5] != expected_hash:
                return {
                    "valid": False,
                    "verified_entries": row[0] - 1,
                    "invalid_sequence": row[0],
                }
            previous_hash = row[5]
        return {"valid": True, "verified_entries": len(rows)}

    @_serialized
    def recent_journal(self, *, limit: int = 100) -> list[dict[str, object]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        rows = self._connection.execute(
            """
            SELECT sequence, recorded_at, event, details_json,
                previous_hash, entry_hash
            FROM aria_journal ORDER BY sequence DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "sequence": row[0],
                "recorded_at": row[1],
                "event": row[2],
                "details": json.loads(row[3]),
                "previous_hash": row[4],
                "entry_hash": row[5],
            }
            for row in reversed(rows)
        ]

    @_serialized
    def export_all(self) -> dict[str, object]:
        mission_ids = self._connection.execute(
            "SELECT id FROM aria_missions ORDER BY created_at"
        ).fetchall()
        hypothesis_ids = self._connection.execute(
            "SELECT id FROM aria_hypotheses ORDER BY created_at"
        ).fetchall()
        journal_rows = self._connection.execute(
            """
            SELECT sequence, recorded_at, event, details_json,
                previous_hash, entry_hash
            FROM aria_journal ORDER BY sequence
            """
        ).fetchall()
        commitment_ids = self._connection.execute(
            "SELECT id FROM aria_commitments ORDER BY created_at"
        ).fetchall()
        note_ids = self._connection.execute(
            "SELECT id FROM aria_notes ORDER BY created_at"
        ).fetchall()
        handoffs = self._connection.execute(
            """
            SELECT id, summary, note_id, created_at
            FROM aria_session_handoffs ORDER BY created_at
            """
        ).fetchall()
        return {
            "format_version": 1,
            "missions": [self.get_mission(row[0]) for row in mission_ids],
            "hypotheses": [self.get_hypothesis(row[0]) for row in hypothesis_ids],
            "journal": [
                {
                    "sequence": row[0],
                    "recorded_at": row[1],
                    "event": row[2],
                    "details": json.loads(row[3]),
                    "previous_hash": row[4],
                    "entry_hash": row[5],
                }
                for row in journal_rows
            ],
            "commitments": [
                self.get_commitment(row[0]) for row in commitment_ids
            ],
            "notes": [self.get_note(row[0]) for row in note_ids],
            "session_handoffs": [
                {
                    "id": row[0],
                    "summary": row[1],
                    "note_id": row[2],
                    "created_at": row[3],
                }
                for row in handoffs
            ],
            "journal_verification": self.verify_journal(),
            "tool_proposals": self.list_tool_proposals(status="all"),
            "change_proposals": [
                self.get_change_proposal(row[0])
                for row in self._connection.execute(
                    "SELECT id FROM aria_change_proposals ORDER BY created_at"
                ).fetchall()
            ],
        }

    @_serialized
    def clear_all(self) -> None:
        with self._connection:
            for table in (
                "aria_milestones",
                "aria_evidence",
                "aria_missions",
                "aria_hypotheses",
                "aria_journal",
                "aria_tool_proposals",
                "aria_change_proposals",
                "aria_commitments",
                "aria_session_handoffs",
                "aria_notes",
            ):
                self._connection.execute(f"DELETE FROM {table}")

    @_serialized
    def close(self) -> None:
        self._connection.close()


class ARIAAdaptiveSystem:
    """Compose the adaptive optimizer with bounded ARIA-inspired capabilities."""

    _READ_ONLY_TOOLS = frozenset(
        {
            "status",
            "mission_list",
            "hypothesis_list",
            "journal_verify",
            "proposal_list",
            "commitment_list",
            "context_snapshot",
        }
    )
    _MUTATING_TOOLS = frozenset(
        {
            "mission_add",
            "mission_update",
            "milestone_add",
            "milestone_complete",
            "hypothesis_add",
            "evidence_add",
            "benchmark_run",
            "commitment_add",
            "commitment_resolve",
            "note_add",
            "note_mark_read",
            "session_handoff",
        }
    )
    _ALL_TOOLS = _READ_ONLY_TOOLS | _MUTATING_TOOLS | {"change_proposal"}

    def __init__(
        self,
        controller: MetacognitiveOptimizer,
        *,
        state_path: str | Path,
    ) -> None:
        if not isinstance(controller, MetacognitiveOptimizer):
            raise ValueError("controller must be a MetacognitiveOptimizer")
        self._controller = controller
        self._store = SQLiteARIAStore(state_path)

    def status(self) -> dict[str, object]:
        report = self._controller.inspect()
        missions = self._store.list_missions(limit=100)
        hypotheses = self._store.list_hypotheses(limit=100)
        return {
            "system": "ARIA + Adaptive Agent",
            "mode": "bounded, inspectable computation",
            "latest_optimizer_report": asdict(report) if report is not None else None,
            "cognitive_architecture": (
                self._controller.inspect_cognitive_architecture()
            ),
            "missions": {
                "total": len(missions),
                "active": sum(item["status"] == "active" for item in missions),
            },
            "hypotheses": {
                "total": len(hypotheses),
                "with_evidence": sum(bool(item["evidence"]) for item in hypotheses),
            },
            "commitments": {
                "pending": len(self._store.list_commitments(status="pending")),
            },
            "notes": {
                "unread": len(self._store.list_notes(unread_only=True)),
            },
            "journal": self._store.verify_journal(),
            "interpretation": (
                "Mood and architecture values are computational summaries, "
                "not evidence of subjective experience."
            ),
        }

    @staticmethod
    def tool_catalog() -> list[dict[str, object]]:
        """Return fixed tool schemas; mutating actions are proposal-only."""
        return [
            {
                "name": "status",
                "mode": "read_only",
                "arguments": {},
            },
            {
                "name": "mission_list",
                "mode": "read_only",
                "arguments": {"status": "optional active|paused|completed|cancelled|all"},
            },
            {
                "name": "hypothesis_list",
                "mode": "read_only",
                "arguments": {"limit": "optional integer 1..100"},
            },
            {
                "name": "journal_verify",
                "mode": "read_only",
                "arguments": {},
            },
            {
                "name": "proposal_list",
                "mode": "read_only",
                "arguments": {"status": "optional pending|approved|rejected|all"},
            },
            {
                "name": "commitment_list",
                "mode": "read_only_local_sensitive",
                "arguments": {
                    "status": "optional pending|kept|broken|cancelled|all"
                },
            },
            {
                "name": "context_snapshot",
                "mode": "read_only_local_sensitive",
                "arguments": {},
            },
            {
                "name": "mission_add",
                "mode": "requires_human_approval",
                "arguments": {"description": "string", "priority": "optional integer 1..5"},
            },
            {
                "name": "mission_update",
                "mode": "requires_human_approval",
                "arguments": {
                    "mission_id": "string",
                    "status": "optional active|paused|completed|cancelled",
                    "progress": "optional number 0..100",
                },
            },
            {
                "name": "milestone_add",
                "mode": "requires_human_approval",
                "arguments": {"mission_id": "string", "description": "string"},
            },
            {
                "name": "milestone_complete",
                "mode": "requires_human_approval",
                "arguments": {"mission_id": "string", "milestone_id": "string"},
            },
            {
                "name": "hypothesis_add",
                "mode": "requires_human_approval",
                "arguments": {
                    "statement": "string",
                    "prior_confidence": "optional number 0..1",
                },
            },
            {
                "name": "evidence_add",
                "mode": "requires_human_approval",
                "arguments": {
                    "hypothesis_id": "string",
                    "statement": "string",
                    "supports": "boolean",
                    "weight": "number 0..1",
                    "source": "provenance string",
                },
            },
            {
                "name": "commitment_add",
                "mode": "requires_human_approval",
                "arguments": {
                    "promiser": "string",
                    "promisee": "string",
                    "statement": "string",
                    "context": "optional string",
                },
            },
            {
                "name": "commitment_resolve",
                "mode": "requires_human_approval",
                "arguments": {
                    "commitment_id": "string",
                    "status": "kept|broken|cancelled",
                    "evidence": "optional string; required for kept",
                    "reason": "optional string; required for broken/cancelled",
                },
            },
            {
                "name": "note_add",
                "mode": "requires_human_approval_and_consent",
                "arguments": {
                    "text": "string",
                    "author": "string",
                    "category": "handoff|reflection|context",
                },
            },
            {
                "name": "note_mark_read",
                "mode": "requires_human_approval",
                "arguments": {"note_id": "string", "reader": "string"},
            },
            {
                "name": "session_handoff",
                "mode": "requires_human_approval_and_consent",
                "arguments": {
                    "summary": "string",
                    "author": "string",
                    "note_for_future": "optional string",
                },
            },
            {
                "name": "benchmark_run",
                "mode": "requires_human_approval",
                "arguments": {
                    "problem": "built-in benchmark name",
                    "budget": "optional integer 1..250",
                },
            },
            {
                "name": "change_proposal",
                "mode": "proposal_only",
                "arguments": {
                    "name": "string",
                    "rationale": "string",
                    "diff_text": "text only; never applied",
                },
            },
        ]

    def request_tool(
        self, name: str, arguments: dict[str, object] | None = None
    ) -> dict[str, object]:
        """Run read-only tools; queue every state-changing action for review."""
        if not isinstance(name, str) or name not in self._ALL_TOOLS:
            raise ValueError("tool is not in the fixed ARIA integration catalog")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be a mapping")
        normalized = self._validate_tool_arguments(name, arguments)
        if name in self._READ_ONLY_TOOLS:
            return {"status": "completed", "result": self._dispatch(name, normalized)}
        if name == "change_proposal":
            return {
                "status": "proposal_saved_for_human_review",
                "result": self._store.create_change_proposal(**normalized),
            }
        proposal = self._store.create_tool_proposal(name, normalized)
        return {"status": "awaiting_human_approval", "proposal": proposal}

    def approve_tool_proposal(
        self,
        proposal_id: str,
        *,
        approver: str,
        confirmation: str,
    ) -> dict[str, object]:
        """Host-side approval entry point; never listed as a model-callable tool."""
        proposal_id = _text(proposal_id, "proposal_id", limit=64)
        approver = _text(approver, "approver", limit=100)
        if confirmation != f"APPROVE {proposal_id}":
            raise PermissionError("confirmation must exactly match 'APPROVE <id>'")
        proposal = self._store.get_tool_proposal(proposal_id)
        if proposal["status"] != "pending":
            raise ValueError("tool proposal is no longer pending")
        arguments = self._validate_tool_arguments(
            proposal["name"],
            proposal["arguments"],
        )
        result = self._dispatch(proposal["name"], arguments)
        resolved = self._store.resolve_tool_proposal(
            proposal_id,
            status="approved",
            approver=approver,
            result=result,
        )
        return {"status": "approved_and_executed", "proposal": resolved}

    def reject_tool_proposal(
        self, proposal_id: str, *, approver: str, reason: str
    ) -> dict[str, object]:
        proposal_id = _text(proposal_id, "proposal_id", limit=64)
        approver = _text(approver, "approver", limit=100)
        reason = _text(reason, "reason", limit=1000)
        resolved = self._store.resolve_tool_proposal(
            proposal_id,
            status="rejected",
            approver=approver,
            result={"reason": reason},
        )
        return {"status": "rejected", "proposal": resolved}

    def review_change_proposal(
        self,
        proposal_id: str,
        *,
        reviewer: str,
        approve_for_manual_review: bool,
        note: str,
    ) -> dict[str, object]:
        """Record a human review decision; approval never applies source changes."""
        return self._store.review_change_proposal(
            proposal_id,
            reviewer=reviewer,
            approve_for_manual_review=approve_for_manual_review,
            note=note,
        )

    def export_all(self) -> dict[str, object]:
        return {
            "format_version": 1,
            "adaptive_agent": self._controller.export_memory(),
            "aria_integration": self._store.export_all(),
        }

    def forget_all(self, *, confirmation: str) -> dict[str, object]:
        if confirmation != _ERASURE_CONFIRMATION:
            raise PermissionError(
                f"confirmation must exactly match '{_ERASURE_CONFIRMATION}'"
            )
        self._controller.forget_all_memory()
        self._store.clear_all()
        return {
            "cleared": True,
            "scope": (
                "adaptive-controller state and ARIA integration records; "
                "exported copies and backups outside this database are unaffected"
            ),
        }

    def close(self) -> None:
        """Close the ARIA sidecar connection; the caller owns the controller."""
        self._store.close()

    @staticmethod
    def _validate_tool_arguments(
        name: str, arguments: dict[str, object]
    ) -> dict[str, object]:
        expected = {
            "status": set(),
            "mission_list": {"status"},
            "hypothesis_list": {"limit"},
            "journal_verify": set(),
            "proposal_list": {"status"},
            "commitment_list": {"status"},
            "context_snapshot": set(),
            "mission_add": {"description", "priority"},
            "mission_update": {"mission_id", "status", "progress"},
            "milestone_add": {"mission_id", "description"},
            "milestone_complete": {"mission_id", "milestone_id"},
            "hypothesis_add": {"statement", "prior_confidence"},
            "evidence_add": {
                "hypothesis_id",
                "statement",
                "supports",
                "weight",
                "source",
            },
            "benchmark_run": {"problem", "budget"},
            "change_proposal": {"name", "rationale", "diff_text"},
            "commitment_add": {"promiser", "promisee", "statement", "context"},
            "commitment_resolve": {
                "commitment_id",
                "status",
                "evidence",
                "reason",
            },
            "note_add": {"text", "author", "category"},
            "note_mark_read": {"note_id", "reader"},
            "session_handoff": {"summary", "author", "note_for_future"},
        }[name]
        if set(arguments) - expected:
            raise ValueError(f"{name} contains unsupported arguments")
        required = {
            "status": set(),
            "mission_list": set(),
            "hypothesis_list": set(),
            "journal_verify": set(),
            "proposal_list": set(),
            "commitment_list": set(),
            "context_snapshot": set(),
            "mission_add": {"description"},
            "mission_update": {"mission_id"},
            "milestone_add": {"mission_id", "description"},
            "milestone_complete": {"mission_id", "milestone_id"},
            "hypothesis_add": {"statement"},
            "evidence_add": {
                "hypothesis_id",
                "statement",
                "supports",
                "weight",
                "source",
            },
            "benchmark_run": {"problem"},
            "change_proposal": {"name", "rationale", "diff_text"},
            "commitment_add": {"promiser", "promisee", "statement"},
            "commitment_resolve": {"commitment_id", "status"},
            "note_add": {"text", "author"},
            "note_mark_read": {"note_id", "reader"},
            "session_handoff": {"summary", "author"},
        }[name]
        if not required.issubset(arguments):
            raise ValueError(f"{name} is missing required arguments")
        if name == "status" or name == "journal_verify":
            return {}
        if name == "mission_list":
            status = arguments.get("status", "all")
            if not isinstance(status, str) or status not in {
                "active",
                "paused",
                "completed",
                "cancelled",
                "all",
            }:
                raise ValueError("invalid mission status filter")
            return {"status": status}
        if name == "hypothesis_list":
            limit = arguments.get("limit", 20)
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
                raise ValueError("limit must be an integer from 1 to 100")
            return {"limit": limit}
        if name == "proposal_list":
            status = arguments.get("status", "pending")
            if not isinstance(status, str) or status not in {
                "pending",
                "approved",
                "rejected",
                "all",
            }:
                raise ValueError("invalid proposal status")
            return {"status": status}
        if name == "commitment_list":
            status = arguments.get("status", "pending")
            if not isinstance(status, str) or status not in {
                "pending",
                "kept",
                "broken",
                "cancelled",
                "all",
            }:
                raise ValueError("invalid commitment status")
            return {"status": status}
        if name == "context_snapshot":
            return {}
        if name == "mission_add":
            description = _text(arguments["description"], "mission description", limit=500)
            priority = arguments.get("priority", 2)
            if isinstance(priority, bool) or not isinstance(priority, int) or not 1 <= priority <= 5:
                raise ValueError("priority must be an integer from 1 to 5")
            return {"description": description, "priority": priority}
        if name == "mission_update":
            mission_id = _text(arguments["mission_id"], "mission_id", limit=64)
            status = arguments.get("status")
            progress = arguments.get("progress")
            if status is None and progress is None:
                raise ValueError("mission_update needs a status or progress")
            if status is not None and status not in {
                "active",
                "paused",
                "completed",
                "cancelled",
            }:
                raise ValueError("invalid mission status")
            return {
                "mission_id": mission_id,
                "status": status,
                "progress": (
                    _bounded_number(progress, "progress", 0, 100)
                    if progress is not None
                    else None
                ),
            }
        if name == "milestone_add":
            return {
                "mission_id": _text(arguments["mission_id"], "mission_id", limit=64),
                "description": _text(
                    arguments["description"], "milestone description", limit=500
                ),
            }
        if name == "milestone_complete":
            return {
                "mission_id": _text(arguments["mission_id"], "mission_id", limit=64),
                "milestone_id": _text(
                    arguments["milestone_id"], "milestone_id", limit=64
                ),
            }
        if name == "hypothesis_add":
            confidence = arguments.get("prior_confidence", 0.5)
            return {
                "statement": _text(arguments["statement"], "hypothesis", limit=1000),
                "prior_confidence": _bounded_number(
                    confidence, "prior_confidence", 0, 1
                ),
            }
        if name == "evidence_add":
            if not isinstance(arguments["supports"], bool):
                raise ValueError("supports must be a boolean")
            return {
                "hypothesis_id": _text(
                    arguments["hypothesis_id"], "hypothesis_id", limit=64
                ),
                "statement": _text(
                    arguments["statement"], "evidence statement", limit=1000
                ),
                "supports": arguments["supports"],
                "weight": _bounded_number(arguments["weight"], "weight", 0, 1),
                "source": _text(arguments["source"], "evidence source", limit=300),
            }
        if name == "benchmark_run":
            problem = arguments["problem"]
            if not isinstance(problem, str) or problem not in {
                case.name for case in benchmark_cases()
            }:
                raise ValueError("problem must be a built-in benchmark name")
            budget = arguments.get("budget", 100)
            if (
                isinstance(budget, bool)
                or not isinstance(budget, int)
                or not 1 <= budget <= _MAX_BENCHMARK_BUDGET
            ):
                raise ValueError(
                    f"budget must be an integer from 1 to {_MAX_BENCHMARK_BUDGET}"
                )
            return {"problem": problem, "budget": budget}
        if name == "commitment_add":
            context = arguments.get("context", "")
            if not isinstance(context, str) or len(context) > 500:
                raise ValueError("context must be a string no longer than 500 characters")
            return {
                "promiser": _text(arguments["promiser"], "promiser", limit=100),
                "promisee": _text(arguments["promisee"], "promisee", limit=100),
                "statement": _text(
                    arguments["statement"], "commitment", limit=1000
                ),
                "context": context,
            }
        if name == "commitment_resolve":
            status = arguments["status"]
            if not isinstance(status, str) or status not in {
                "kept",
                "broken",
                "cancelled",
            }:
                raise ValueError("invalid commitment status")
            evidence = arguments.get("evidence", "")
            reason = arguments.get("reason", "")
            if not isinstance(evidence, str) or len(evidence) > 500:
                raise ValueError("evidence must be a string no longer than 500 characters")
            if not isinstance(reason, str) or len(reason) > 500:
                raise ValueError("reason must be a string no longer than 500 characters")
            if status == "kept" and not evidence.strip():
                raise ValueError("evidence is required to mark a commitment kept")
            if status in {"broken", "cancelled"} and not reason.strip():
                raise ValueError("reason is required to resolve this commitment")
            return {
                "commitment_id": _text(
                    arguments["commitment_id"], "commitment_id", limit=64
                ),
                "status": status,
                "evidence": evidence,
                "reason": reason,
            }
        if name == "note_add":
            category = arguments.get("category", "handoff")
            if not isinstance(category, str) or category not in {
                "handoff",
                "reflection",
                "context",
            }:
                raise ValueError("invalid note category")
            return {
                "text": _text(arguments["text"], "note", limit=1000),
                "author": _text(arguments["author"], "author", limit=100),
                "category": category,
            }
        if name == "note_mark_read":
            return {
                "note_id": _text(arguments["note_id"], "note_id", limit=64),
                "reader": _text(arguments["reader"], "reader", limit=100),
            }
        if name == "session_handoff":
            note = arguments.get("note_for_future")
            if note is not None:
                note = _text(note, "future note", limit=1000)
            return {
                "summary": _text(
                    arguments["summary"], "session summary", limit=2000
                ),
                "author": _text(arguments["author"], "author", limit=100),
                "note_for_future": note,
            }
        if name == "change_proposal":
            return {
                "name": _text(arguments["name"], "proposal name", limit=100),
                "rationale": _text(
                    arguments["rationale"], "proposal rationale", limit=2000
                ),
                "diff_text": arguments["diff_text"],
            }
        raise ValueError("unsupported fixed tool")

    def _dispatch(
        self, name: str, arguments: dict[str, object]
    ) -> object:
        if name == "status":
            return self.status()
        if name == "mission_list":
            return self._store.list_missions(**arguments)
        if name == "hypothesis_list":
            return self._store.list_hypotheses(**arguments)
        if name == "journal_verify":
            return self._store.verify_journal()
        if name == "proposal_list":
            return self._store.list_tool_proposals(**arguments)
        if name == "commitment_list":
            return self._store.list_commitments(**arguments)
        if name == "context_snapshot":
            return self._store.context_snapshot()
        if name == "mission_add":
            return self._store.create_mission(**arguments)
        if name == "mission_update":
            return self._store.update_mission(**arguments)
        if name == "milestone_add":
            return self._store.add_milestone(**arguments)
        if name == "milestone_complete":
            return self._store.complete_milestone(**arguments)
        if name == "hypothesis_add":
            return self._store.create_hypothesis(**arguments)
        if name == "evidence_add":
            return self._store.add_evidence(**arguments)
        if name == "benchmark_run":
            return self._run_benchmark(**arguments)
        if name == "commitment_add":
            return self._store.create_commitment(**arguments)
        if name == "commitment_resolve":
            return self._store.resolve_commitment(**arguments)
        if name == "note_add":
            return self._store.create_note(**arguments, consent=True)
        if name == "note_mark_read":
            return self._store.mark_note_read(**arguments)
        if name == "session_handoff":
            return self._store.record_session_handoff(**arguments, consent=True)
        if name == "change_proposal":
            return self._store.create_change_proposal(**arguments)
        raise ValueError("unsupported fixed tool")

    def _run_benchmark(self, *, problem: str, budget: int) -> dict[str, object]:
        case = next(item for item in benchmark_cases() if item.name == problem)
        result = self._controller.minimize(
            case.objective,
            case.bounds,
            task_context=case.transfer_context,
            max_evaluations=budget,
            constraints=case.constraints,
        )
        report = self._controller.inspect()
        output = {
            "problem": problem,
            "x": result.x,
            "value": result.value,
            "feasible": result.feasible,
            "constraint_violation": result.constraint_violation,
            "evaluations": result.evaluations,
            "self_assessment": asdict(report) if report is not None else None,
        }
        self._store.record_event(
            "optimization_completed",
            {
                "problem": problem,
                "evaluations": result.evaluations,
                "feasible": result.feasible,
                "value": result.value if math.isfinite(result.value) else None,
            },
        )
        return output
