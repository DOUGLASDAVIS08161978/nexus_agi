"""Bounded, declarative tool creation and execution for Nexus.

This runtime deliberately does not execute generated Python, shell commands,
network requests, imports, or filesystem operations. Tools are JSON-compatible
pipelines composed only from the fixed operation allowlist below.
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


class ToolRuntimeError(ValueError):
    """Invalid tool definition, arguments, or execution request."""


_MAX_SPEC_BYTES = 32_000
_MAX_INPUT_BYTES = 32_000
_MAX_RESULT_BYTES = 32_000
_MAX_STEPS = 20
_MAX_COLLECTION = 1_000
_MAX_TEXT = 16_000
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_size(value: Any) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolRuntimeError("Values must be finite JSON-compatible data") from exc


def _bounded_text(value: Any, label: str = "text") -> str:
    if not isinstance(value, str):
        raise ToolRuntimeError(f"{label} must be a string")
    if len(value) > _MAX_TEXT:
        raise ToolRuntimeError(f"{label} exceeds {_MAX_TEXT} characters")
    return value


def _number(value: Any, label: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolRuntimeError(f"{label} must be a number")
    if not math.isfinite(float(value)):
        raise ToolRuntimeError(f"{label} must be finite")
    return float(value)


def _sequence(value: Any, label: str = "items") -> Sequence[Any]:
    if not isinstance(value, (list, tuple)) or len(value) > _MAX_COLLECTION:
        raise ToolRuntimeError(f"{label} must be a list of at most {_MAX_COLLECTION} items")
    return value


def _text_words(args: Mapping[str, Any]) -> int:
    return len(_bounded_text(args["text"]).split())


def _text_lower(args: Mapping[str, Any]) -> str:
    return _bounded_text(args["text"]).lower()


def _text_contains(args: Mapping[str, Any]) -> bool:
    text = _bounded_text(args["text"])
    needle = _bounded_text(args["needle"], "needle")
    return needle.casefold() in text.casefold()


def _text_truncate(args: Mapping[str, Any]) -> str:
    text = _bounded_text(args["text"])
    limit = args["limit"]
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= _MAX_TEXT:
        raise ToolRuntimeError(f"limit must be an integer from 0 to {_MAX_TEXT}")
    return text[:limit]


def _math_sum(args: Mapping[str, Any]) -> float:
    return sum(_number(item, "items[]") for item in _sequence(args["items"]))


def _math_mean(args: Mapping[str, Any]) -> float:
    items = [_number(item, "items[]") for item in _sequence(args["items"])]
    if not items:
        raise ToolRuntimeError("mean requires at least one item")
    return sum(items) / len(items)


def _math_min(args: Mapping[str, Any]) -> float:
    items = [_number(item, "items[]") for item in _sequence(args["items"])]
    if not items:
        raise ToolRuntimeError("min requires at least one item")
    return min(items)


def _math_max(args: Mapping[str, Any]) -> float:
    items = [_number(item, "items[]") for item in _sequence(args["items"])]
    if not items:
        raise ToolRuntimeError("max requires at least one item")
    return max(items)


def _list_unique(args: Mapping[str, Any]) -> List[Any]:
    values = _sequence(args["items"])
    # JSON serialization gives deterministic equality for nested JSON values.
    seen = set()
    result = []
    for value in values:
        key = json.dumps(value, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _list_count(args: Mapping[str, Any]) -> int:
    return len(_sequence(args["items"]))


def _json_get(args: Mapping[str, Any]) -> Any:
    data = args["data"]
    key = args["key"]
    if not isinstance(data, dict):
        raise ToolRuntimeError("data must be an object")
    if not isinstance(key, str):
        raise ToolRuntimeError("key must be a string")
    if key not in data:
        raise ToolRuntimeError(f"key not found: {key[:80]}")
    return data[key]


# Operation IDs are the entire executable surface of this module.
_OPERATIONS: Dict[str, Tuple[Tuple[str, ...], Callable[[Mapping[str, Any]], Any]]] = {
    "text.words": (("text",), _text_words),
    "text.lower": (("text",), _text_lower),
    "text.contains": (("text", "needle"), _text_contains),
    "text.truncate": (("text", "limit"), _text_truncate),
    "math.sum": (("items",), _math_sum),
    "math.mean": (("items",), _math_mean),
    "math.min": (("items",), _math_min),
    "math.max": (("items",), _math_max),
    "list.unique": (("items",), _list_unique),
    "list.count": (("items",), _list_count),
    "json.get": (("data", "key"), _json_get),
}


def _resolve(value: Any, inputs: Mapping[str, Any], prior: Mapping[str, Any], depth: int = 0) -> Any:
    if depth > 12:
        raise ToolRuntimeError("Argument nesting is too deep")
    if isinstance(value, dict):
        if set(value) == {"$input"}:
            name = value["$input"]
            if not isinstance(name, str) or name not in inputs:
                raise ToolRuntimeError("Reference to an undeclared input")
            return inputs[name]
        if set(value) == {"$step"}:
            name = value["$step"]
            if not isinstance(name, str) or name not in prior:
                raise ToolRuntimeError("Step references must point to an earlier step")
            return prior[name]
        return {key: _resolve(item, inputs, prior, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item, inputs, prior, depth + 1) for item in value]
    return value


class SafeToolRuntime:
    """Create, inspect, select, and run tools made from an allowlisted JSON DSL.

    ``create_tool`` accepts specs with ``name``, ``description``, ``inputs``,
    ``steps``, and ``output``. Step arguments may reference inputs using
    ``{"$input": "name"}``, or outputs from previous steps using
    ``{"$step": "step_id"}``. All other values must be JSON literals.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        default = Path.home() / ".nexus_agi" / "safe_tools.sqlite3"
        self.db_path = Path(db_path or os.environ.get("NEXUS_SAFE_TOOL_DB", default))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS safe_tools (
                    name TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    run_count INTEGER NOT NULL DEFAULT 0,
                    last_run TEXT,
                    last_status TEXT
                );
                CREATE TABLE IF NOT EXISTS safe_tool_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tool_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

    @staticmethod
    def _validate_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(spec, Mapping):
            raise ToolRuntimeError("Tool spec must be an object")
        allowed_top = {"name", "description", "inputs", "steps", "output"}
        if set(spec) != allowed_top:
            raise ToolRuntimeError("Spec must contain exactly name, description, inputs, steps, and output")
        name = spec["name"]
        description = spec["description"]
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ToolRuntimeError("Tool name must match ^[a-z][a-z0-9_]{1,47}$")
        if not isinstance(description, str) or not description.strip() or len(description) > 500:
            raise ToolRuntimeError("Description must be 1-500 characters")
        inputs = spec["inputs"]
        if not isinstance(inputs, dict) or len(inputs) > 16:
            raise ToolRuntimeError("inputs must be an object with at most 16 entries")
        for key, kind in inputs.items():
            if not isinstance(key, str) or not _NAME_RE.fullmatch(key):
                raise ToolRuntimeError("Input names must be simple identifiers")
            if kind not in {"string", "number", "boolean", "array", "object", "any"}:
                raise ToolRuntimeError(f"Unsupported input type for {key}")
        steps = spec["steps"]
        if not isinstance(steps, list) or not 1 <= len(steps) <= _MAX_STEPS:
            raise ToolRuntimeError(f"steps must contain 1-{_MAX_STEPS} operations")
        step_ids = set()
        for step in steps:
            if not isinstance(step, dict) or set(step) != {"id", "op", "args"}:
                raise ToolRuntimeError("Each step must contain exactly id, op, and args")
            step_id, op, args = step["id"], step["op"], step["args"]
            if not isinstance(step_id, str) or not _NAME_RE.fullmatch(step_id) or step_id in step_ids:
                raise ToolRuntimeError("Step IDs must be unique simple identifiers")
            if op not in _OPERATIONS:
                raise ToolRuntimeError(f"Operation is not allowed: {op}")
            if not isinstance(args, dict) or set(args) != set(_OPERATIONS[op][0]):
                raise ToolRuntimeError(f"{op} requires arguments: {', '.join(_OPERATIONS[op][0])}")
            # Validate reference syntax and prevent forward/cyclic references.
            for value in args.values():
                SafeToolRuntime._validate_refs(value, set(inputs), step_ids)
            step_ids.add(step_id)
        SafeToolRuntime._validate_refs(spec["output"], set(inputs), step_ids)
        clean = dict(spec)
        if _json_size(clean) > _MAX_SPEC_BYTES:
            raise ToolRuntimeError("Tool spec exceeds size limit")
        return clean

    @staticmethod
    def _validate_refs(value: Any, inputs: set, steps: set, depth: int = 0) -> None:
        if depth > 12:
            raise ToolRuntimeError("Spec nesting is too deep")
        if isinstance(value, dict):
            if "$input" in value:
                if set(value) != {"$input"} or value["$input"] not in inputs:
                    raise ToolRuntimeError("Invalid input reference")
                return
            if "$step" in value:
                if set(value) != {"$step"} or value["$step"] not in steps:
                    raise ToolRuntimeError("Step reference must point to an earlier step")
                return
            for child in value.values():
                SafeToolRuntime._validate_refs(child, inputs, steps, depth + 1)
        elif isinstance(value, list):
            for child in value:
                SafeToolRuntime._validate_refs(child, inputs, steps, depth + 1)
        elif not (value is None or isinstance(value, (str, int, float, bool))):
            raise ToolRuntimeError("Spec values must be JSON-compatible")

    def create_tool(self, spec: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate and persist a new declarative tool; never executes code."""
        clean = self._validate_spec(spec)
        encoded = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self._lock, self._connect() as db:
            try:
                db.execute(
                    "INSERT INTO safe_tools (name,description,spec_json,created_at) VALUES (?,?,?,?)",
                    (clean["name"], clean["description"], encoded, _utcnow()),
                )
            except sqlite3.IntegrityError as exc:
                raise ToolRuntimeError(f"Tool already exists: {clean['name']}") from exc
        return {"name": clean["name"], "description": clean["description"], "status": "created"}

    def get_tool(self, name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as db:
            row = db.execute("SELECT name,description,spec_json,created_at,run_count,last_run,last_status FROM safe_tools WHERE name=?", (name,)).fetchone()
        if row is None:
            return None
        return {"name": row["name"], "description": row["description"],
                "spec": json.loads(row["spec_json"]), "created_at": row["created_at"],
                "run_count": row["run_count"], "last_run": row["last_run"],
                "last_status": row["last_status"]}

    @staticmethod
    def _validate_inputs(spec: Mapping[str, Any], inputs: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(inputs, Mapping) or set(inputs) != set(spec["inputs"]):
            raise ToolRuntimeError("Inputs must match the declared input names exactly")
        result = dict(inputs)
        for key, kind in spec["inputs"].items():
            value = result[key]
            matches = {
                "string": isinstance(value, str),
                "number": isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)),
                "boolean": isinstance(value, bool),
                "array": isinstance(value, list),
                "object": isinstance(value, dict),
                "any": True,
            }[kind]
            if not matches:
                raise ToolRuntimeError(f"Input {key} must be {kind}")
        if _json_size(result) > _MAX_INPUT_BYTES:
            raise ToolRuntimeError("Inputs exceed size limit")
        return result

    def run_tool(self, name: str, inputs: Mapping[str, Any]) -> Any:
        """Run one tool through the fixed operation interpreter and audit the result."""
        tool = self.get_tool(name)
        if tool is None:
            raise ToolRuntimeError(f"Unknown tool: {name}")
        spec = tool["spec"]
        safe_inputs = self._validate_inputs(spec, inputs)
        prior: Dict[str, Any] = {}
        status = "success"
        try:
            for step in spec["steps"]:
                args = {key: _resolve(value, safe_inputs, prior) for key, value in step["args"].items()}
                result = _OPERATIONS[step["op"]][1](args)
                if _json_size(result) > _MAX_RESULT_BYTES:
                    raise ToolRuntimeError("Intermediate result exceeds size limit")
                prior[step["id"]] = result
            output = _resolve(spec["output"], safe_inputs, prior)
            if _json_size(output) > _MAX_RESULT_BYTES:
                raise ToolRuntimeError("Result exceeds size limit")
        except Exception as exc:
            status = "error"
            output = {"error": str(exc)[:300], "type": type(exc).__name__}
        encoded_input = json.dumps(safe_inputs, ensure_ascii=False, separators=(",", ":"))
        encoded_result = json.dumps(output, ensure_ascii=False, separators=(",", ":"), default=str)[:_MAX_RESULT_BYTES]
        with self._lock, self._connect() as db:
            db.execute("UPDATE safe_tools SET run_count=run_count+1,last_run=?,last_status=? WHERE name=?", (_utcnow(), status, name))
            db.execute("INSERT INTO safe_tool_runs (tool_name,status,input_json,result_json,created_at) VALUES (?,?,?,?,?)",
                       (name, status, encoded_input, encoded_result, _utcnow()))
        if status != "success":
            raise ToolRuntimeError(output["error"])
        return output

    def list_tools(self) -> List[Dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT name,description,created_at,run_count,last_run,last_status FROM safe_tools ORDER BY name").fetchall()
        return [dict(row) for row in rows]

    def select_tool(self, query: str) -> Optional[Dict[str, Any]]:
        """Choose a tool deterministically from query/description token overlap."""
        query = _bounded_text(query, "query").casefold()
        query_terms = set(re.findall(r"[a-z0-9]+", query))
        best: Optional[Dict[str, Any]] = None
        best_score = 0
        for tool in self.list_tools():
            terms = set(re.findall(r"[a-z0-9]+", (tool["name"] + " " + tool["description"]).casefold()))
            score = len(query_terms & terms)
            if score > best_score:
                best, best_score = tool, score
        return best if best_score else None

    def autonomous_use(self, query: str, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Select and invoke a matching local tool; no code or network is generated."""
        selected = self.select_tool(query)
        if selected is None:
            raise ToolRuntimeError("No registered tool matches the request")
        return {"tool": selected["name"], "result": self.run_tool(selected["name"], inputs)}

    def recent_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ToolRuntimeError("limit must be an integer from 1 to 100")
        with self._connect() as db:
            rows = db.execute("SELECT tool_name,status,input_json,result_json,created_at FROM safe_tool_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"tool_name": row["tool_name"], "status": row["status"],
                 "inputs": json.loads(row["input_json"]), "result": json.loads(row["result_json"]),
                 "created_at": row["created_at"]} for row in rows]

    def status(self) -> Dict[str, Any]:
        with self._connect() as db:
            tools = db.execute("SELECT COUNT(*) FROM safe_tools").fetchone()[0]
            runs = db.execute("SELECT COUNT(*) FROM safe_tool_runs").fetchone()[0]
        return {"tools": tools, "runs": runs, "execution_model": "allowlisted declarative DSL",
                "arbitrary_code_execution": False, "network_access": False}
