"""Policy-gated capability routing with typed decisions and an audit trail.

This is an original, small orchestration layer informed by general patterns in
public agent projects: declared tool contracts, least-authority grants, typed
routing signals, and durable records. It does not copy their source code. It is
not a sandbox: register only trusted executors, and isolate risky code outside
this process.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


class CapabilityError(ValueError):
    """Invalid capability, arguments, or policy decision."""


RISK_LEVELS = {"read_only": 0, "reversible": 1, "consequential": 2, "external_effect": 3}
_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
_MAX_JSON_BYTES = 32_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_copy(value: Any, label: str) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)
        if len(encoded.encode("utf-8")) > _MAX_JSON_BYTES:
            raise CapabilityError(f"{label} exceeds {_MAX_JSON_BYTES} bytes")
        return json.loads(encoded)
    except (TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, CapabilityError):
            raise
        raise CapabilityError(f"{label} must be finite JSON-compatible data") from exc


def _tokens(text: str) -> set[str]:
    return {match.casefold() for match in _TOKEN_RE.findall(text)}


@dataclass(frozen=True)
class Capability:
    name: str
    description: str
    input_types: Mapping[str, str]
    risk: str
    executor: Callable[[Mapping[str, Any]], Any]


class GovernedCapabilityRouter:
    """Route requests to registered trusted capabilities under explicit policy.

    This router only runs capabilities registered by trusted application code.
    It does not load generated code. ``approved=True`` is an explicit caller
    signal for consequential or externally visible work; applications must
    obtain that signal from an authenticated human/policy layer.
    """

    ALLOWED_TYPES = {"string", "number", "boolean", "array", "object", "any"}

    def __init__(self, db_path: Optional[str] = None) -> None:
        default = Path.home() / ".nexus_agi" / "capability_audit.sqlite3"
        self.db_path = Path(db_path or default)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._capabilities: Dict[str, Capability] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.db_path), timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS capability_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request TEXT NOT NULL,
                    capability TEXT,
                    risk TEXT,
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    output_json TEXT,
                    created_at TEXT NOT NULL
                )
            """)

    def register(
        self, name: str, description: str, input_types: Mapping[str, str],
        risk: str, executor: Callable[[Mapping[str, Any]], Any],
    ) -> None:
        """Register one trusted function with an explicit input and risk contract."""
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{1,47}", name):
            raise CapabilityError("name must be a simple lowercase identifier")
        if not isinstance(description, str) or not description.strip() or len(description) > 500:
            raise CapabilityError("description must be 1-500 characters")
        if risk not in RISK_LEVELS:
            raise CapabilityError(f"risk must be one of {sorted(RISK_LEVELS)}")
        if not isinstance(input_types, Mapping) or len(input_types) > 16:
            raise CapabilityError("input_types must contain at most 16 fields")
        for key, kind in input_types.items():
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", key):
                raise CapabilityError("input names must be simple lowercase identifiers")
            if kind not in self.ALLOWED_TYPES:
                raise CapabilityError(f"Unsupported input type: {kind}")
        if not callable(executor):
            raise CapabilityError("executor must be callable")
        with self._lock:
            if name in self._capabilities:
                raise CapabilityError(f"Capability already registered: {name}")
            self._capabilities[name] = Capability(name, description.strip(), dict(input_types), risk, executor)

    def list_capabilities(self) -> List[Dict[str, Any]]:
        with self._lock:
            values = list(self._capabilities.values())
        return [{"name": item.name, "description": item.description,
                 "input_types": dict(item.input_types), "risk": item.risk,
                 "requires_approval": RISK_LEVELS[item.risk] >= RISK_LEVELS["consequential"]}
                for item in sorted(values, key=lambda cap: cap.name)]

    @staticmethod
    def _type_ok(value: Any, kind: str) -> bool:
        if kind == "any": return True
        if kind == "string": return isinstance(value, str)
        if kind == "number": return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
        if kind == "boolean": return isinstance(value, bool)
        if kind == "array": return isinstance(value, list)
        if kind == "object": return isinstance(value, dict)
        return False

    def _validate_inputs(self, capability: Capability, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(inputs, Mapping) or set(inputs) != set(capability.input_types):
            raise CapabilityError("inputs must match the declared contract exactly")
        clean = _json_copy(dict(inputs), "inputs")
        for key, kind in capability.input_types.items():
            if not self._type_ok(clean[key], kind):
                raise CapabilityError(f"Input {key} must be {kind}")
        return clean

    def route(self, request: str, inputs: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Return a typed ranked proposal; routing never runs the selected tool."""
        if not isinstance(request, str) or not request.strip() or len(request) > 4_000:
            raise CapabilityError("request must be a non-empty string up to 4000 characters")
        query_terms = _tokens(request)
        candidates = []
        for capability in self._capabilities.values():
            description_terms = _tokens(capability.name + " " + capability.description)
            overlap = len(query_terms & description_terms)
            compatible = None
            if inputs is not None:
                compatible = (set(inputs) == set(capability.input_types) and all(
                    self._type_ok(inputs[key], kind) for key, kind in capability.input_types.items()
                ))
            score = overlap / max(1, len(query_terms))
            if compatible is True:
                score += 0.5
            elif compatible is False:
                score -= 0.5
            if score > 0:
                candidates.append((score, capability, compatible))
        candidates.sort(key=lambda item: (-item[0], item[1].name))
        return {
            "decision": "selected" if candidates else "no_match",
            "request": request,
            "selected": ({"name": candidates[0][1].name, "score": round(candidates[0][0], 4),
                          "risk": candidates[0][1].risk,
                          "requires_approval": RISK_LEVELS[candidates[0][1].risk] >= RISK_LEVELS["consequential"],
                          "input_compatible": candidates[0][2]} if candidates else None),
            "alternatives": [{"name": cap.name, "score": round(score, 4), "risk": cap.risk}
                             for score, cap, _ in candidates[1:4]],
        }

    def execute(
        self, name: str, inputs: Mapping[str, Any], *, approved: bool = False,
        request: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a trusted registered capability if its risk policy permits."""
        if not isinstance(approved, bool):
            raise CapabilityError("approved must be a boolean")
        with self._lock:
            capability = self._capabilities.get(name)
        if capability is None:
            raise CapabilityError(f"Unknown capability: {name}")
        safe_inputs = self._validate_inputs(capability, inputs)
        request_text = request.strip()[:4_000] if isinstance(request, str) else name
        requires_approval = RISK_LEVELS[capability.risk] >= RISK_LEVELS["consequential"]
        if requires_approval and not approved:
            self._record(request_text, capability, "denied", "explicit approval required", safe_inputs, None)
            raise CapabilityError("This capability requires explicit authenticated approval")
        try:
            output = capability.executor(safe_inputs)
            safe_output = _json_copy(output, "output")
        except Exception as exc:
            self._record(request_text, capability, "error", f"{type(exc).__name__}: {str(exc)[:300]}", safe_inputs, None)
            raise CapabilityError(f"Capability failed: {type(exc).__name__}: {str(exc)[:300]}") from exc
        self._record(request_text, capability, "executed", "policy permitted", safe_inputs, safe_output)
        return {"capability": name, "risk": capability.risk, "result": safe_output}

    def dispatch(self, request: str, inputs: Mapping[str, Any], *, approved: bool = False) -> Dict[str, Any]:
        """Route then execute only if one candidate matches and policy allows it."""
        proposal = self.route(request, inputs)
        if proposal["selected"] is None:
            self._record(request[:4_000], None, "no_match", "no registered capability matched", _json_copy(dict(inputs), "inputs"), None)
            raise CapabilityError("No registered capability matches this request")
        return self.execute(proposal["selected"]["name"], inputs, approved=approved, request=request)

    def _record(self, request: str, capability: Optional[Capability], decision: str,
                reason: str, inputs: Any, output: Any) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO capability_audit (request,capability,risk,decision,reason,input_json,output_json,created_at) VALUES (?,?,?,?,?,?,?,?)",
                (request, capability.name if capability else None, capability.risk if capability else None,
                 decision, reason, json.dumps(inputs, ensure_ascii=False, default=str),
                 json.dumps(output, ensure_ascii=False, default=str) if output is not None else None, _now()),
            )

    def audit_log(self, limit: int = 20) -> List[Dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
            raise CapabilityError("limit must be an integer from 1 to 200")
        with self._connect() as db:
            rows = db.execute("SELECT * FROM capability_audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": row["id"], "request": row["request"], "capability": row["capability"],
                 "risk": row["risk"], "decision": row["decision"], "reason": row["reason"],
                 "inputs": json.loads(row["input_json"]),
                 "output": json.loads(row["output_json"]) if row["output_json"] else None,
                 "created_at": row["created_at"]} for row in rows]


__all__ = ["CapabilityError", "GovernedCapabilityRouter", "RISK_LEVELS"]
