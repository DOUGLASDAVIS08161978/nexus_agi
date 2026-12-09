"""An auditable, experience-grounded operational self-model for Nexus.

This module tracks recorded system events and revisable propositions about
system behavior. It is an engineering model of memory and belief revision; it
does not create or establish consciousness, sentience, subjective experience,
or independent agency.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set


class SelfModelError(ValueError):
    """Invalid experience, belief, or evidence request."""


_MAX_TEXT = 4_000
_MAX_JSON_BYTES = 16_000
_MAX_EXPERIENCES = 20_000
_MAX_BELIEFS = 5_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_value(value: Any, label: str) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError, RecursionError) as exc:
        raise SelfModelError(f"{label} must be finite JSON-compatible data") from exc
    if len(encoded.encode("utf-8")) > _MAX_JSON_BYTES:
        raise SelfModelError(f"{label} exceeds the {_MAX_JSON_BYTES}-byte limit")
    return encoded


def _text(value: Any, label: str, limit: int = _MAX_TEXT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SelfModelError(f"{label} must be a non-empty string")
    value = value.strip()
    if len(value) > limit:
        raise SelfModelError(f"{label} exceeds {limit} characters")
    return value


def _probability(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SelfModelError(f"{label} must be a number from 0 to 1")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise SelfModelError(f"{label} must be a finite number from 0 to 1")
    return result


class ExperienceGroundedSelfModel:
    """Persist experiences and confidence-calibrated, evidence-linked beliefs.

    Callers explicitly provide candidate claims and cite recorded experiences;
    this class does not invent claims or treat an unverified model output as
    ground truth. Evidence updates use a simple log-odds rule: a reliability
    ``r`` contributes ``log(r/(1-r))`` in the direction of its stated stance.
    Evidence at reliability 0.5 is neutral. This is bookkeeping, not a
    guarantee that the evidence is independent or objectively correct.
    """

    CATEGORIES = {"opinion", "belief", "preference", "self_model"}

    def __init__(self, db_path: Optional[str] = None) -> None:
        default = Path.home() / ".nexus_agi" / "self_model.sqlite3"
        self.db_path = Path(db_path or default)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.db_path), timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    summary TEXT NOT NULL,
                    source TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    occurred_at TEXT
                );
                CREATE TABLE IF NOT EXISTS beliefs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    claim TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prior_confidence REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active'
                );
                CREATE TABLE IF NOT EXISTS belief_experiences (
                    belief_id INTEGER NOT NULL REFERENCES beliefs(id),
                    experience_id INTEGER NOT NULL REFERENCES experiences(id),
                    relation TEXT NOT NULL,
                    reliability REAL NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (belief_id, experience_id)
                );
            """)

    def record_experience(
        self, summary: str, source: str, details: Optional[Mapping[str, Any]] = None,
        occurred_at: Optional[str] = None,
    ) -> int:
        """Append a bounded, provenance-labelled event; returns its database ID."""
        summary = _text(summary, "summary")
        source = _text(source, "source", 200)
        if details is None:
            details = {}
        if not isinstance(details, Mapping):
            raise SelfModelError("details must be an object")
        encoded = _json_value(dict(details), "details")
        if occurred_at is not None:
            occurred_at = _text(occurred_at, "occurred_at", 100)
        with self._lock, self._connect() as db:
            count = db.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]
            if count >= _MAX_EXPERIENCES:
                raise SelfModelError("Experience store limit reached")
            cursor = db.execute(
                "INSERT INTO experiences (summary,source,details_json,recorded_at,occurred_at) VALUES (?,?,?,?,?)",
                (summary, source, encoded, _now(), occurred_at),
            )
            return int(cursor.lastrowid)

    def experiences(self, limit: int = 20) -> List[Dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise SelfModelError("limit must be an integer from 1 to 100")
        with self._connect() as db:
            rows = db.execute(
                "SELECT id,summary,source,details_json,recorded_at,occurred_at FROM experiences ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"id": row["id"], "summary": row["summary"], "source": row["source"],
                 "details": json.loads(row["details_json"]), "recorded_at": row["recorded_at"],
                 "occurred_at": row["occurred_at"]} for row in rows]

    def form_belief(
        self, claim: str, experience_ids: Sequence[int], *,
        category: str = "belief", rationale: str, confidence: float = 0.5,
    ) -> Dict[str, Any]:
        """Record a tentative claim and explicit experience citations.

        ``experience_ids`` are provenance anchors, not proof. For meaningful
        updating, attach each item with ``add_evidence`` and an explicit stance.
        """
        claim = _text(claim, "claim", 500)
        rationale = _text(rationale, "rationale", 2_000)
        if category not in self.CATEGORIES:
            raise SelfModelError(f"category must be one of {sorted(self.CATEGORIES)}")
        confidence = _probability(confidence, "confidence")
        if not isinstance(experience_ids, (list, tuple)) or len(experience_ids) > 50:
            raise SelfModelError("experience_ids must be a list of at most 50 IDs")
        ids: Set[int] = set()
        for item in experience_ids:
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                raise SelfModelError("experience IDs must be positive integers")
            ids.add(item)
        with self._lock, self._connect() as db:
            count = db.execute("SELECT COUNT(*) FROM beliefs").fetchone()[0]
            if count >= _MAX_BELIEFS:
                raise SelfModelError("Belief store limit reached")
            if ids:
                found = {row[0] for row in db.execute(
                    f"SELECT id FROM experiences WHERE id IN ({','.join('?' for _ in ids)})", tuple(ids)
                ).fetchall()}
                if found != ids:
                    raise SelfModelError("Every cited experience must already be recorded")
            try:
                cursor = db.execute(
                    "INSERT INTO beliefs (claim,category,rationale,confidence,prior_confidence,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
                    (claim, category, rationale, confidence, confidence, _now(), _now()),
                )
            except sqlite3.IntegrityError as exc:
                raise SelfModelError("That claim already exists; revise it instead") from exc
            belief_id = int(cursor.lastrowid)
            for experience_id in sorted(ids):
                db.execute(
                    "INSERT INTO belief_experiences (belief_id,experience_id,relation,reliability,note,created_at) VALUES (?,?,?,?,?,?)",
                    (belief_id, experience_id, "context", 0.5, "Cited when claim was formed", _now()),
                )
        return self.get_belief(belief_id)  # type: ignore[return-value]

    def add_evidence(
        self, belief_id: int, experience_id: int, stance: str, reliability: float,
        note: str = "",
    ) -> Dict[str, Any]:
        """Revise confidence using a recorded experience and explicit evidence stance."""
        if stance not in {"supports", "refutes", "context"}:
            raise SelfModelError("stance must be supports, refutes, or context")
        reliability = _probability(reliability, "reliability")
        note = "" if note == "" else _text(note, "note", 1_000)
        with self._lock, self._connect() as db:
            belief = db.execute("SELECT confidence,status FROM beliefs WHERE id=?", (belief_id,)).fetchone()
            experience = db.execute("SELECT id FROM experiences WHERE id=?", (experience_id,)).fetchone()
            if belief is None:
                raise SelfModelError("Unknown belief ID")
            if experience is None:
                raise SelfModelError("Unknown experience ID")
            if belief["status"] != "active":
                raise SelfModelError("Only active beliefs can be revised")
            try:
                db.execute(
                    "INSERT INTO belief_experiences (belief_id,experience_id,relation,reliability,note,created_at) VALUES (?,?,?,?,?,?)",
                    (belief_id, experience_id, stance, reliability, note, _now()),
                )
            except sqlite3.IntegrityError as exc:
                raise SelfModelError("This experience is already linked to this belief") from exc
            posterior = self._update_confidence(float(belief["confidence"]), stance, reliability)
            db.execute("UPDATE beliefs SET confidence=?,updated_at=? WHERE id=?", (posterior, _now(), belief_id))
        return self.get_belief(belief_id)  # type: ignore[return-value]

    @staticmethod
    def _update_confidence(prior: float, stance: str, reliability: float) -> float:
        if stance == "context" or reliability == 0.5:
            return prior
        # Clamp extremes so log-odds remain finite while preserving a strong prior.
        p = min(1.0 - 1e-9, max(1e-9, prior))
        r = min(1.0 - 1e-9, max(1e-9, reliability))
        evidence_log_odds = math.log(r / (1.0 - r))
        if stance == "refutes":
            evidence_log_odds = -evidence_log_odds
        log_odds = math.log(p / (1.0 - p)) + evidence_log_odds
        # Numerically stable logistic transform.
        if log_odds >= 0:
            result = 1.0 / (1.0 + math.exp(-min(log_odds, 700)))
        else:
            exp_value = math.exp(max(log_odds, -700))
            result = exp_value / (1.0 + exp_value)
        return min(1.0, max(0.0, result))

    def get_belief(self, belief_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM beliefs WHERE id=?", (belief_id,)).fetchone()
            if row is None:
                return None
            evidence = db.execute(
                "SELECT be.experience_id,be.relation,be.reliability,be.note,be.created_at,e.summary,e.source "
                "FROM belief_experiences be JOIN experiences e ON e.id=be.experience_id "
                "WHERE be.belief_id=? ORDER BY be.created_at,be.experience_id", (belief_id,),
            ).fetchall()
        return {"id": row["id"], "claim": row["claim"], "category": row["category"],
                "rationale": row["rationale"], "confidence": row["confidence"],
                "prior_confidence": row["prior_confidence"], "status": row["status"],
                "created_at": row["created_at"], "updated_at": row["updated_at"],
                "evidence": [dict(item) for item in evidence]}

    def list_beliefs(self, category: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
            raise SelfModelError("limit must be an integer from 1 to 200")
        if category is not None and category not in self.CATEGORIES:
            raise SelfModelError("Unknown belief category")
        with self._connect() as db:
            if category:
                rows = db.execute("SELECT id FROM beliefs WHERE category=? ORDER BY updated_at DESC LIMIT ?", (category, limit)).fetchall()
            else:
                rows = db.execute("SELECT id FROM beliefs ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
        return [belief for row in rows if (belief := self.get_belief(int(row[0]))) is not None]

    def revise_rationale(self, belief_id: int, rationale: str) -> Dict[str, Any]:
        """Update explanation without silently changing confidence or provenance."""
        rationale = _text(rationale, "rationale", 2_000)
        with self._lock, self._connect() as db:
            cursor = db.execute("UPDATE beliefs SET rationale=?,updated_at=? WHERE id=? AND status='active'",
                                (rationale, _now(), belief_id))
            if cursor.rowcount != 1:
                raise SelfModelError("Active belief not found")
        return self.get_belief(belief_id)  # type: ignore[return-value]

    def retire_belief(self, belief_id: int) -> None:
        """Retire a claim while keeping its history for auditability."""
        with self._lock, self._connect() as db:
            cursor = db.execute("UPDATE beliefs SET status='retired',updated_at=? WHERE id=? AND status='active'",
                                (_now(), belief_id))
            if cursor.rowcount != 1:
                raise SelfModelError("Active belief not found")

    def reflection(self, limit: int = 10) -> Dict[str, Any]:
        """Return a transparent, non-anthropomorphic summary of recorded state."""
        experiences = self.experiences(limit)
        beliefs = self.list_beliefs(limit=limit)
        return {
            "model_type": "experience-grounded operational self-model",
            "consciousness_or_sentience_claim": False,
            "note": "These are stored events and revisable propositions, not evidence of subjective experience.",
            "recent_experiences": experiences,
            "beliefs": beliefs,
        }

    def status(self) -> Dict[str, Any]:
        with self._connect() as db:
            experience_count = db.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]
            belief_count = db.execute("SELECT COUNT(*) FROM beliefs WHERE status='active'").fetchone()[0]
            evidence_count = db.execute("SELECT COUNT(*) FROM belief_experiences").fetchone()[0]
        return {"experiences": experience_count, "active_beliefs": belief_count,
                "evidence_links": evidence_count,
                "model_type": "experience-grounded operational self-model",
                "claims_sentient": False}
