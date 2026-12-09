"""Read-only Nexus AGI Directory discovery with human-reviewed activation.

Directory entries are untrusted metadata. This module can fetch the one
configured public seed document, validate and stage metadata, and recommend a
registered local capability. It does NOT call discovered endpoint URLs, send
credentials, install plugins, or trust seed-provided auth instructions. Actual
work is delegated only to capabilities already registered with
GovernedCapabilityRouter.
"""
from __future__ import annotations

import ipaddress
import json
import re
import sqlite3
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from nexus_agi.governed_capability_router import CapabilityError, GovernedCapabilityRouter


OFFICIAL_SEEDS_URL = "https://nexus-agi.com/.well-known/seeds-public.json"
_MAX_DOCUMENT_BYTES = 2_000_000
_MAX_ENTRIES = 2_000
_MAX_TEXT = 2_000
_ALLOWED_STATUSES = {"stable", "beta", "experimental", "deprecated", "unknown"}
_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,199}$")


class DirectoryError(ValueError):
    """Invalid directory metadata or catalog operation."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _small_text(value: Any, label: str, limit: int = _MAX_TEXT, required: bool = False) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()):
        raise DirectoryError(f"{label} must be a {'non-empty ' if required else ''}string")
    value = value.strip()
    if len(value) > limit:
        raise DirectoryError(f"{label} exceeds {limit} characters")
    return value


def _safe_https_url(value: Any, label: str = "endpoint") -> str:
    url = _small_text(value, label, 2_000, required=True)
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise DirectoryError(f"{label} must be an HTTPS URL without embedded credentials")
    if parsed.port not in (None, 443):
        raise DirectoryError(f"{label} must use the standard HTTPS port")
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".localhost", ".local", ".internal", ".test")):
        raise DirectoryError(f"{label} cannot target a local or internal hostname")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and (not address.is_global or address.is_multicast or address.is_reserved):
        raise DirectoryError(f"{label} cannot target a private, reserved, or non-global IP")
    return url


class DirectoryCatalog:
    """Stage public API metadata; require review before connecting to local tools."""

    def __init__(self, db_path: str) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS directory_entries (
                    entry_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    capabilities_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    docs_url TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'pending_review',
                    local_capability TEXT,
                    reviewed_by TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS directory_imports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_url TEXT NOT NULL,
                    entries_seen INTEGER NOT NULL,
                    entries_staged INTEGER NOT NULL,
                    imported_at TEXT NOT NULL
                );
            """)

    @staticmethod
    def _normalize_entry(item: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(item, Mapping):
            raise DirectoryError("Each directory entry must be an object")
        entry_id = item.get("id") or item.get("agi_uri")
        name = item.get("name")
        if not isinstance(entry_id, str) or not _NAME_RE.fullmatch(entry_id):
            raise DirectoryError("Entry id must be a bounded identifier/URI")
        name = _small_text(name, "name", 200, required=True)
        endpoint = _safe_https_url(item.get("endpoint"))
        docs_url = item.get("docs", "")
        if docs_url:
            docs_url = _safe_https_url(docs_url, "docs")
        capabilities = item.get("capabilities", [])
        if not isinstance(capabilities, list) or len(capabilities) > 64:
            raise DirectoryError("capabilities must be a list of at most 64 items")
        clean_capabilities = []
        for capability in capabilities:
            value = _small_text(capability, "capability", 100, required=True)
            if value not in clean_capabilities:
                clean_capabilities.append(value)
        status = item.get("status", "unknown")
        if not isinstance(status, str):
            raise DirectoryError("status must be a string")
        status = status.lower()
        if status not in _ALLOWED_STATUSES:
            status = "unknown"
        provider_value = item.get("provider", "")
        if isinstance(provider_value, Mapping):
            provider_value = provider_value.get("name", "")
        provider = _small_text(provider_value, "provider", 200)
        notes = _small_text(item.get("notes", ""), "notes", 1_000)
        # Never persist raw authentication metadata, headers, keys, or pricing text.
        canonical = {"id": entry_id, "name": name, "endpoint": endpoint,
                     "capabilities": clean_capabilities, "status": status,
                     "docs": docs_url, "provider": provider, "notes": notes}
        fingerprint = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return {**canonical, "fingerprint": fingerprint}

    def import_document(self, document: Any, source_url: str = OFFICIAL_SEEDS_URL) -> Dict[str, int]:
        """Validate and stage entries from a JSON array or ``{apis: [...]}`` object."""
        source_url = _safe_https_url(source_url, "source_url")
        if isinstance(document, (str, bytes)):
            raw = document.decode("utf-8") if isinstance(document, bytes) else document
            if len(raw.encode("utf-8")) > _MAX_DOCUMENT_BYTES:
                raise DirectoryError("Directory document exceeds size limit")
            try:
                document = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise DirectoryError("Directory document is not valid JSON") from exc
        if isinstance(document, dict):
            entries = document.get("apis", document.get("seeds"))
        else:
            entries = document
        if not isinstance(entries, list) or len(entries) > _MAX_ENTRIES:
            raise DirectoryError(f"Directory must contain a list of at most {_MAX_ENTRIES} entries")
        staged = 0
        with self._lock, self._connect() as db:
            for raw_entry in entries:
                entry = self._normalize_entry(raw_entry)
                prior = db.execute("SELECT fingerprint,state FROM directory_entries WHERE entry_id=?",
                                   (entry["id"],)).fetchone()
                if prior and prior["fingerprint"] == entry["fingerprint"]:
                    continue
                # Changed metadata loses approval and must be reviewed again.
                db.execute("""
                    INSERT INTO directory_entries
                    (entry_id,name,endpoint,capabilities_json,status,docs_url,provider,notes,
                     source_url,fingerprint,state,local_capability,reviewed_by,updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?, 'pending_review',NULL,NULL,?)
                    ON CONFLICT(entry_id) DO UPDATE SET
                      name=excluded.name, endpoint=excluded.endpoint,
                      capabilities_json=excluded.capabilities_json, status=excluded.status,
                      docs_url=excluded.docs_url, provider=excluded.provider, notes=excluded.notes,
                      source_url=excluded.source_url, fingerprint=excluded.fingerprint,
                      state='pending_review', local_capability=NULL, reviewed_by=NULL,
                      updated_at=excluded.updated_at
                """, (entry["id"], entry["name"], entry["endpoint"],
                      json.dumps(entry["capabilities"], ensure_ascii=False), entry["status"],
                      entry["docs"], entry["provider"], entry["notes"], source_url,
                      entry["fingerprint"], _now()))
                staged += 1
            db.execute("INSERT INTO directory_imports (source_url,entries_seen,entries_staged,imported_at) VALUES (?,?,?,?)",
                       (source_url, len(entries), staged, _now()))
        return {"entries_seen": len(entries), "entries_staged": staged}

    def fetch_official_seeds(self, timeout: float = 10.0) -> Dict[str, int]:
        """Fetch only the configured official seed URL; redirects must remain on its host."""
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 30:
            raise DirectoryError("timeout must be between 1 and 30 seconds")
        request = urllib.request.Request(
            OFFICIAL_SEEDS_URL,
            headers={"Accept": "application/json", "User-Agent": "NexusAGI-DirectoryClient/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=float(timeout)) as response:
                final_url = response.geturl()
                if urlsplit(final_url).scheme != "https" or urlsplit(final_url).hostname != "nexus-agi.com":
                    raise DirectoryError("Seed URL redirected outside the official host")
                raw = response.read(_MAX_DOCUMENT_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DirectoryError(f"Could not fetch official seed document: {type(exc).__name__}") from exc
        if len(raw) > _MAX_DOCUMENT_BYTES:
            raise DirectoryError("Directory document exceeds size limit")
        return self.import_document(raw, OFFICIAL_SEEDS_URL)

    def list_entries(self, state: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise DirectoryError("limit must be an integer from 1 to 500")
        if state is not None and state not in {"pending_review", "approved", "rejected"}:
            raise DirectoryError("state must be pending_review, approved, rejected, or None")
        with self._connect() as db:
            if state:
                rows = db.execute("SELECT * FROM directory_entries WHERE state=? ORDER BY name LIMIT ?", (state, limit)).fetchall()
            else:
                rows = db.execute("SELECT * FROM directory_entries ORDER BY name LIMIT ?", (limit,)).fetchall()
        return [self._row(row) for row in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> Dict[str, Any]:
        return {"id": row["entry_id"], "name": row["name"], "endpoint": row["endpoint"],
                "capabilities": json.loads(row["capabilities_json"]), "status": row["status"],
                "docs": row["docs_url"], "provider": row["provider"], "notes": row["notes"],
                "source": row["source_url"], "state": row["state"],
                "local_capability": row["local_capability"], "reviewed_by": row["reviewed_by"],
                "updated_at": row["updated_at"]}

    def approve(self, entry_id: str, reviewer: str, local_capability: str) -> Dict[str, Any]:
        """Map directory metadata to an existing local governed capability.

        Approval never enables arbitrary HTTP calls to the directory endpoint.
        The mapped capability must already be registered in the supplied router.
        """
        reviewer = _small_text(reviewer, "reviewer", 120, required=True)
        local_capability = _small_text(local_capability, "local_capability", 48, required=True)
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,47}", local_capability):
            raise DirectoryError("local_capability must be a simple lowercase identifier")
        with self._lock, self._connect() as db:
            target = db.execute("SELECT 1 FROM directory_entries WHERE entry_id=?", (entry_id,)).fetchone()
            if target is None:
                raise DirectoryError("Unknown directory entry")
            db.execute("UPDATE directory_entries SET state='approved',local_capability=?,reviewed_by=?,updated_at=? WHERE entry_id=?",
                       (local_capability, reviewer, _now(), entry_id))
        return next(item for item in self.list_entries(limit=500) if item["id"] == entry_id)

    def reject(self, entry_id: str, reviewer: str) -> None:
        reviewer = _small_text(reviewer, "reviewer", 120, required=True)
        with self._lock, self._connect() as db:
            cursor = db.execute("UPDATE directory_entries SET state='rejected',reviewed_by=?,updated_at=? WHERE entry_id=?",
                                (reviewer, _now(), entry_id))
            if cursor.rowcount != 1:
                raise DirectoryError("Unknown directory entry")

    def search(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        query = _small_text(query, "query", 500, required=True).casefold()
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise DirectoryError("limit must be an integer from 1 to 100")
        tokens = set(re.findall(r"[a-z0-9]+", query))
        ranked = []
        for entry in self.list_entries(limit=500):
            haystack = " ".join([entry["name"], entry["provider"], entry["notes"], *entry["capabilities"]]).casefold()
            overlap = len(tokens & set(re.findall(r"[a-z0-9]+", haystack)))
            if overlap:
                ranked.append((overlap, entry))
        ranked.sort(key=lambda pair: (-pair[0], pair[1]["name"]))
        return [entry for _, entry in ranked[:limit]]

    def dispatch_approved(
        self, router: GovernedCapabilityRouter, entry_id: str,
        inputs: Mapping[str, Any], *, approved: bool = False,
    ) -> Dict[str, Any]:
        """Use a reviewed local mapping through the governed router, never the remote URL."""
        with self._connect() as db:
            row = db.execute("SELECT * FROM directory_entries WHERE entry_id=?", (entry_id,)).fetchone()
        if row is None:
            raise DirectoryError("Unknown directory entry")
        entry = self._row(row)
        if entry["state"] != "approved" or not entry["local_capability"]:
            raise DirectoryError("Directory entry has not been reviewed and mapped")
        try:
            return router.execute(entry["local_capability"], inputs, approved=approved,
                                  request=f"Directory mapping {entry_id}")
        except CapabilityError:
            raise


__all__ = ["DirectoryCatalog", "DirectoryError", "OFFICIAL_SEEDS_URL"]
