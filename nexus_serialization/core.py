"""NEXUS serialization boundary: deterministic, bounded, collision-safe JSON.
Only mapping keys are normalized; values are never rewritten.
"""
from __future__ import annotations
import hashlib, hmac, json, math, re
from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = 1
_CASES = {"camel", "snake", "kebab", "pascal", "constant", "lower", "upper", "title"}
_WORD_BOUNDARY_1 = re.compile(r"([a-z0-9])([A-Z])")
_WORD_BOUNDARY_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")

class SerializationError(ValueError):
    """Raised when a payload cannot be represented safely and unambiguously."""

def _words(value: str) -> list[str]:
    value = _WORD_BOUNDARY_2.sub(r"\1 \2", value)
    value = _WORD_BOUNDARY_1.sub(r"\1 \2", value)
    return [part.lower() for part in _NON_ALNUM.split(value) if part]

def normalize_key(value: str, case: str) -> str:
    if case not in _CASES:
        raise SerializationError(f"unsupported key case: {case}")
    parts = _words(value)
    if not parts:
        raise SerializationError("key becomes empty after normalization")
    if case == "snake": return "_".join(parts)
    if case == "kebab": return "-".join(parts)
    if case == "constant": return "_".join(parts).upper()
    if case == "lower": return " ".join(parts)
    if case == "upper": return " ".join(parts).upper()
    if case == "title": return " ".join(p.capitalize() for p in parts)
    if case == "pascal": return "".join(p.capitalize() for p in parts)
    return parts[0] + "".join(p.capitalize() for p in parts[1:])

def _validate_and_transform(value: Any, case: str, *, max_depth: int, max_nodes: int) -> Any:
    seen: set[int] = set()
    count = 0
    def walk(item: Any, depth: int) -> Any:
        nonlocal count
        count += 1
        if count > max_nodes: raise SerializationError(f"payload exceeds max_nodes={max_nodes}")
        if depth > max_depth: raise SerializationError(f"payload exceeds max_depth={max_depth}")
        if item is None or isinstance(item, (str, bool, int)): return item
        if isinstance(item, float):
            if not math.isfinite(item): raise SerializationError("NaN and Infinity are not valid JSON values")
            return item
        if isinstance(item, (dict, list)):
            ident = id(item)
            if ident in seen: raise SerializationError("cyclic payload is not serializable")
            seen.add(ident)
            try:
                if isinstance(item, list): return [walk(v, depth + 1) for v in item]
                out, origins = {}, {}
                for key, child in item.items():
                    if not isinstance(key, str): raise SerializationError("object keys must be strings")
                    new_key = normalize_key(key, case)
                    if new_key in out:
                        raise SerializationError(f"key collision after normalization: {origins[new_key]!r} and {key!r} -> {new_key!r}")
                    origins[new_key] = key
                    out[new_key] = walk(child, depth + 1)
                return out
            finally: seen.remove(ident)
        raise SerializationError(f"unsupported JSON value type: {type(item).__name__}")
    return walk(value, 0)

def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def serialize_payload(payload: Any, *, key_case: str = "snake", max_depth: int = 64, max_nodes: int = 100_000) -> Any:
    return _validate_and_transform(payload, key_case, max_depth=max_depth, max_nodes=max_nodes)

def encode_record(payload: Any, *, key_case: str = "snake", source: str = "nexus", max_depth: int = 64, max_nodes: int = 100_000) -> str:
    normalized = serialize_payload(payload, key_case=key_case, max_depth=max_depth, max_nodes=max_nodes)
    body = {"schemaVersion": SCHEMA_VERSION, "format": "nexus-json", "keyCase": key_case, "source": source, "payload": normalized}
    digest = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    record = {**body, "sha256": digest, "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return canonical_json(record)

def decode_record(serialized: str) -> Any:
    try: record = json.loads(serialized)
    except (TypeError, json.JSONDecodeError) as exc: raise SerializationError(f"invalid serialized JSON: {exc}") from exc
    if not isinstance(record, dict) or record.get("format") != "nexus-json": raise SerializationError("not a NEXUS serialization record")
    if record.get("schemaVersion") != SCHEMA_VERSION: raise SerializationError("unsupported serialization schema version")
    digest = record.get("sha256")
    body = {k: record[k] for k in ("schemaVersion", "format", "keyCase", "source", "payload") if k in record}
    expected = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    if not isinstance(digest, str) or not hmac.compare_digest(digest, expected): raise SerializationError("record integrity check failed")
    return record.get("payload")
