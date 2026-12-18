"""SQLite-backed, non-executable long-term memory for optimizer experiences."""

from __future__ import annotations

import json
import sqlite3
from functools import wraps
from threading import RLock
from typing import Any


def _serialized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._connection_lock:
            return method(self, *args, **kwargs)

    return wrapped


USER_PROFILE_CATEGORIES = frozenset(
    {
        "name",
        "interests",
        "communication_preferences",
        "projects",
        "goals",
        "values",
    }
)


def validate_user_fact(category: str, fact: str) -> tuple[str, str]:
    if not isinstance(category, str) or category not in USER_PROFILE_CATEGORIES:
        raise ValueError(
            "category must be one of: "
            + ", ".join(sorted(USER_PROFILE_CATEGORIES))
        )
    if (
        not isinstance(fact, str)
        or not fact.strip()
        or len(fact.strip()) > 500
        or any(ord(character) < 32 and character not in "\t\n" for character in fact)
    ):
        raise ValueError("fact must be 1-500 printable characters")
    return category, fact.strip()


def validate_support_goal(domain: str, goal: str) -> tuple[str, str]:
    if (
        not isinstance(domain, str)
        or not domain.strip()
        or len(domain.strip()) > 80
        or any(ord(character) < 32 for character in domain)
    ):
        raise ValueError("domain must be 1-80 printable characters")
    if (
        not isinstance(goal, str)
        or not goal.strip()
        or len(goal.strip()) > 1000
        or any(ord(character) < 32 and character not in "\t\n" for character in goal)
    ):
        raise ValueError("goal must be 1-1000 printable characters")
    return domain.strip(), goal.strip()


class SQLiteLongTermMemory:
    """Persist the latest controller snapshot and an append-only run journal."""

    def __init__(self, path: str) -> None:
        if not isinstance(path, str) or not path:
            raise ValueError("memory database path must be a non-empty string")
        self._connection_lock = RLock()
        self._connection = sqlite3.connect(path, check_same_thread=False)
        version = self._connection.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1, 2, 3, 4, 5, 6):
            self._connection.close()
            raise ValueError(f"unsupported long-term memory schema version: {version}")
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS controller_state (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    snapshot_json TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_number INTEGER NOT NULL,
                    task_context TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    report_json TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS experiences_context_id "
                "ON experiences(task_context, id DESC)"
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS research_experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    source TEXT NOT NULL,
                    result_count INTEGER NOT NULL,
                    discovered_topics_json TEXT NOT NULL DEFAULT '[]',
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profile (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(category, fact)
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profile_seeds (
                    seed_name TEXT PRIMARY KEY,
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS support_goals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK (status IN ('active', 'completed')),
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    completed_at TEXT
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS autonomous_research_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    source TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS research_topic_id "
                "ON research_experiences(topic, id DESC)"
            )
            columns = {
                row[1]
                for row in self._connection.execute(
                    "PRAGMA table_info(research_experiences)"
                )
            }
            if "discovered_topics_json" not in columns:
                self._connection.execute(
                    "ALTER TABLE research_experiences ADD COLUMN "
                    "discovered_topics_json TEXT NOT NULL DEFAULT '[]'"
                )
            self._connection.execute("PRAGMA user_version = 6")

    @_serialized
    def load_snapshot(self) -> str | None:
        row = self._connection.execute(
            "SELECT snapshot_json FROM controller_state WHERE singleton = 1"
        ).fetchone()
        return row[0] if row else None

    @_serialized
    def save(self, snapshot_json: str, report: dict[str, Any]) -> None:
        report_json = json.dumps(report, sort_keys=True, allow_nan=False)
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO controller_state(singleton, snapshot_json)
                VALUES (1, ?)
                ON CONFLICT(singleton) DO UPDATE
                SET snapshot_json = excluded.snapshot_json
                """,
                (snapshot_json,),
            )
            self._connection.execute(
                """
                INSERT INTO experiences(run_number, task_context, report_json)
                VALUES (?, ?, ?)
                """,
                (report["run_number"], report["task_context"], report_json),
            )

    @_serialized
    def recall(
        self, *, limit: int = 20, task_context: str | None = None
    ) -> list[dict[str, Any]]:
        """Return recent structured run summaries, newest first."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if task_context is not None and (
            not isinstance(task_context, str) or not task_context
        ):
            raise ValueError("task_context must be a non-empty string or None")
        if task_context is None:
            rows = self._connection.execute(
                """
                SELECT id, run_number, task_context, recorded_at, report_json
                FROM experiences ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT id, run_number, task_context, recorded_at, report_json
                FROM experiences WHERE task_context = ?
                ORDER BY id DESC LIMIT ?
                """,
                (task_context, limit),
            ).fetchall()
        return [
            {
                "id": row[0],
                "run_number": row[1],
                "task_context": row[2],
                "recorded_at": row[3],
                "report": json.loads(row[4]),
            }
            for row in rows
        ]

    @_serialized
    def record_research(
        self,
        topic: str,
        source: str,
        result_count: int,
        discovered_topics: list[str] | None = None,
    ) -> None:
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("topic must be a non-empty string")
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        if (
            isinstance(result_count, bool)
            or not isinstance(result_count, int)
            or result_count < 0
        ):
            raise ValueError("result_count must be a non-negative integer")
        if discovered_topics is None:
            discovered_topics = []
        if (
            not isinstance(discovered_topics, list)
            or len(discovered_topics) > 3
            or any(
                not isinstance(item, str) or not item.strip() or len(item) > 300
                for item in discovered_topics
            )
        ):
            raise ValueError("discovered_topics must contain at most 3 short titles")
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO research_experiences(
                    topic, source, result_count, discovered_topics_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    topic.strip(),
                    source,
                    result_count,
                    json.dumps(discovered_topics),
                ),
            )

    @_serialized
    def reserve_autonomous_research(
        self, topic: str, source: str, *, daily_limit: int = 3
    ) -> bool:
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("topic must be a non-empty string")
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        if (
            isinstance(daily_limit, bool)
            or not isinstance(daily_limit, int)
            or not 1 <= daily_limit <= 3
        ):
            raise ValueError("daily_limit must be an integer from 1 to 3")
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            count = self._connection.execute(
                """
                SELECT COUNT(*) FROM autonomous_research_runs
                WHERE recorded_at >= datetime('now', '-24 hours')
                """
            ).fetchone()[0]
            if count >= daily_limit:
                return False
            self._connection.execute(
                "INSERT INTO autonomous_research_runs(topic, source) VALUES (?, ?)",
                (topic.strip(), source),
            )
        return True

    @_serialized
    def recall_research(
        self, *, limit: int = 100, topic: str | None = None
    ) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if topic is not None and (not isinstance(topic, str) or not topic.strip()):
            raise ValueError("topic must be a non-empty string or None")
        if topic is None:
            rows = self._connection.execute(
                """
                SELECT id, topic, source, result_count, recorded_at,
                    discovered_topics_json
                FROM research_experiences ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT id, topic, source, result_count, recorded_at,
                    discovered_topics_json
                FROM research_experiences WHERE topic = ?
                ORDER BY id DESC LIMIT ?
                """,
                (topic.strip(), limit),
            ).fetchall()
        return [
            {
                "id": row[0],
                "topic": row[1],
                "source": row[2],
                "result_count": row[3],
                "recorded_at": row[4],
                "discovered_topics": json.loads(row[5]),
            }
            for row in rows
        ]

    @_serialized
    def remember_user_fact(self, category: str, fact: str) -> dict[str, Any]:
        category, fact = validate_user_fact(category, fact)
        with self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO user_profile(category, fact) VALUES (?, ?)",
                (category, fact),
            )
            row = self._connection.execute(
                """
                SELECT id, category, fact, recorded_at FROM user_profile
                WHERE category = ? AND fact = ?
                """,
                (category, fact),
            ).fetchone()
        return {
            "id": row[0],
            "category": row[1],
            "fact": row[2],
            "recorded_at": row[3],
        }

    @_serialized
    def seed_user_facts_once(
        self, seed_name: str, facts: list[tuple[str, str]]
    ) -> bool:
        if (
            not isinstance(seed_name, str)
            or not seed_name.strip()
            or len(seed_name.strip()) > 80
        ):
            raise ValueError("seed_name must be 1-80 characters")
        if not isinstance(facts, list) or not facts:
            raise ValueError("facts must be a non-empty list")
        normalized = [validate_user_fact(category, fact) for category, fact in facts]
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            exists = self._connection.execute(
                "SELECT 1 FROM user_profile_seeds WHERE seed_name = ?",
                (seed_name.strip(),),
            ).fetchone()
            if exists:
                return False
            self._connection.executemany(
                "INSERT OR IGNORE INTO user_profile(category, fact) VALUES (?, ?)",
                normalized,
            )
            self._connection.execute(
                "INSERT INTO user_profile_seeds(seed_name) VALUES (?)",
                (seed_name.strip(),),
            )
        return True

    @_serialized
    def recall_user_profile(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            raise ValueError("limit must be an integer from 1 to 100")
        rows = self._connection.execute(
            """
            SELECT id, category, fact, recorded_at
            FROM user_profile ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "id": row[0],
                "category": row[1],
                "fact": row[2],
                "recorded_at": row[3],
            }
            for row in rows
        ]

    @_serialized
    def forget_user_fact(self, fact_id: int) -> bool:
        if isinstance(fact_id, bool) or not isinstance(fact_id, int) or fact_id < 1:
            raise ValueError("fact_id must be a positive integer")
        with self._connection:
            cursor = self._connection.execute(
                "DELETE FROM user_profile WHERE id = ?", (fact_id,)
            )
        return cursor.rowcount == 1

    @_serialized
    def add_support_goal(self, domain: str, goal: str) -> dict[str, Any]:
        domain, goal = validate_support_goal(domain, goal)
        with self._connection:
            cursor = self._connection.execute(
                "INSERT INTO support_goals(domain, goal) VALUES (?, ?)",
                (domain, goal),
            )
            row = self._connection.execute(
                """
                SELECT id, domain, goal, status, recorded_at, completed_at
                FROM support_goals WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()
        return {
            "id": row[0],
            "domain": row[1],
            "goal": row[2],
            "status": row[3],
            "recorded_at": row[4],
            "completed_at": row[5],
        }

    @_serialized
    def recall_support_goals(
        self, *, status: str = "all", limit: int = 100
    ) -> list[dict[str, Any]]:
        if not isinstance(status, str) or status not in {
            "active",
            "completed",
            "all",
        }:
            raise ValueError("status must be active, completed, or all")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            raise ValueError("limit must be an integer from 1 to 100")
        if status == "all":
            rows = self._connection.execute(
                """
                SELECT id, domain, goal, status, recorded_at, completed_at
                FROM support_goals ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT id, domain, goal, status, recorded_at, completed_at
                FROM support_goals WHERE status = ? ORDER BY id DESC LIMIT ?
                """,
                (status, limit),
            ).fetchall()
        return [
            {
                "id": row[0],
                "domain": row[1],
                "goal": row[2],
                "status": row[3],
                "recorded_at": row[4],
                "completed_at": row[5],
            }
            for row in rows
        ]

    @_serialized
    def next_support_goal(self) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, domain, goal, status, recorded_at, completed_at
            FROM support_goals WHERE status = 'active' ORDER BY id ASC LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "domain": row[1],
            "goal": row[2],
            "status": row[3],
            "recorded_at": row[4],
            "completed_at": row[5],
        }

    @_serialized
    def complete_support_goal(self, goal_id: int) -> bool:
        if isinstance(goal_id, bool) or not isinstance(goal_id, int) or goal_id < 1:
            raise ValueError("goal_id must be a positive integer")
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE support_goals SET status = 'completed',
                    completed_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status = 'active'
                """,
                (goal_id,),
            )
        return cursor.rowcount == 1

    @_serialized
    def export_all(self, controller_snapshot: str) -> dict[str, Any]:
        """Return a JSON-safe export of all stored user and system memory."""
        return {
            "format_version": 1,
            "controller_state": json.loads(controller_snapshot),
            "experiences": [
                {
                    "id": row[0],
                    "run_number": row[1],
                    "task_context": row[2],
                    "recorded_at": row[3],
                    "report": json.loads(row[4]),
                }
                for row in self._connection.execute(
                    """
                    SELECT id, run_number, task_context, recorded_at, report_json
                    FROM experiences ORDER BY id
                    """
                ).fetchall()
            ],
            "research_experiences": [
                {
                    "id": row[0],
                    "topic": row[1],
                    "source": row[2],
                    "result_count": row[3],
                    "discovered_topics": json.loads(row[4]),
                    "recorded_at": row[5],
                }
                for row in self._connection.execute(
                    """
                    SELECT id, topic, source, result_count,
                        discovered_topics_json, recorded_at
                    FROM research_experiences ORDER BY id
                    """
                ).fetchall()
            ],
            "user_profile": self.recall_user_profile(limit=100),
            "user_profile_seeds": [
                {"seed_name": row[0], "recorded_at": row[1]}
                for row in self._connection.execute(
                    "SELECT seed_name, recorded_at FROM user_profile_seeds "
                    "ORDER BY seed_name"
                ).fetchall()
            ],
            "support_goals": self.recall_support_goals(status="all", limit=100),
            "autonomous_research_runs": [
                {
                    "id": row[0],
                    "topic": row[1],
                    "source": row[2],
                    "recorded_at": row[3],
                }
                for row in self._connection.execute(
                    """
                    SELECT id, topic, source, recorded_at
                    FROM autonomous_research_runs ORDER BY id
                    """
                ).fetchall()
            ],
        }

    @_serialized
    def clear_all(self) -> None:
        """Delete every persisted record while retaining the empty schema."""
        with self._connection:
            for table in (
                "controller_state",
                "experiences",
                "research_experiences",
                "user_profile",
                "user_profile_seeds",
                "support_goals",
                "autonomous_research_runs",
            ):
                self._connection.execute(f"DELETE FROM {table}")

    @_serialized
    def close(self) -> None:
        self._connection.close()
