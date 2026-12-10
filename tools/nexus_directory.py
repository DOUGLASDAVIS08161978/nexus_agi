"""
Nexus AGI Directory connector — tools/nexus_directory.py

Connects Nexus AGI to the Nexus AGI Directory, the machine-readable
directory of 133+ AI/AGI APIs.

Sources, in order:
  1. https://nexus-agi.com/.well-known/seeds-public.json   (live, canonical)
  2. https://raw.githubusercontent.com/DOUGLASDAVIS08161978/nexus-agi-directory/main/.well-known/seeds-public.json
     (same file, from the nexus-agi-directory repo on GitHub — used when
     nexus-agi.com itself does not answer, which it did not from this
     computer on 2026-12-09)
  3. Local cached copy: <repo>/.well-known/seeds-public.json
     (143 entries, fetched 2026-12-09, so the system still works offline)

Also loads the repo's own local endpoints in api_endpoints.json
(Nova-Prime core endpoints: user management, RBAC, knowledge graph,
auth, well-being, etc.) as "local seeds".

Honest limits:
- This is a *directory* — a list of endpoints, auth types, capabilities
  and docs. It does not grant access to any of them. Most entries need
  a bearer token / API key (89 bearer, 25 api-key in the 2026-12-09
  copy). No key is stored here, and no key is ever written into a
  generated tool. Keys come from environment variables at run time.
- Entries marked deprecated / experimental / gated are excluded from
  autonomous use by default; stable (130) and active (7) are preferred.
- Nothing here calls an endpoint on its own. Calling is done by the
  tool forge, one explicit call at a time, GET-first.

Usage:
    from tools.nexus_directory import NexusDirectory
    d = NexusDirectory()          # loads cached copy, no network needed
    d.refresh()                   # try live sources, fall back to cache
    d.search("chat")              # entries with the chat capability
    d.by_capability("search")
    d.get("agi://service/openai/chat-completions:v1")
"""

import json
import os
import urllib.request
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

LIVE_URL = "https://nexus-agi.com/.well-known/seeds-public.json"
GITHUB_RAW_URL = (
    "https://raw.githubusercontent.com/DOUGLASDAVIS08161978/"
    "nexus-agi-directory/main/.well-known/seeds-public.json"
)
CACHED_PATH = REPO_ROOT / ".well-known" / "seeds-public.json"
LOCAL_ENDPOINTS_PATH = REPO_ROOT / "api_endpoints.json"

# Statuses Nexus may use autonomously without Douglas asking first.
SAFE_STATUSES = {"stable", "active", "beta"}
# Auth methods that need a key/token — usable only if the env var exists.
KEYED_AUTH = {"bearer", "key", "key_or_bearer", "token", "key+token", "api_key"}


def _fetch_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "NexusAGI/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class NexusDirectory:
    """Index over the Nexus AGI Directory seeds + local endpoints."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else CACHED_PATH
        self.entries: List[Dict[str, Any]] = []
        self.source: str = "none"
        self.local_endpoints: Dict[str, Any] = {}
        self.load_cache()
        self.load_local_endpoints()

    # -- loading ---------------------------------------------------------
    def load_cache(self) -> int:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self.entries = data
                    self.source = f"cache:{self.path}"
            except Exception:
                self.entries = []
        return len(self.entries)

    def load_local_endpoints(self) -> Dict[str, Any]:
        if LOCAL_ENDPOINTS_PATH.exists():
            try:
                self.local_endpoints = json.loads(
                    LOCAL_ENDPOINTS_PATH.read_text(encoding="utf-8")
                )
            except Exception:
                self.local_endpoints = {}
        return self.local_endpoints

    def refresh(self, timeout: int = 20) -> Dict[str, Any]:
        """Try the live directory, then GitHub raw, then keep the cache.

        Returns a report; never raises on a failed fetch.
        """
        for url in (LIVE_URL, GITHUB_RAW_URL):
            try:
                data = _fetch_json(url, timeout=timeout)
                if isinstance(data, list) and data:
                    self.entries = data
                    self.source = url
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self.path.write_text(
                        json.dumps(data, indent=2), encoding="utf-8"
                    )
                    return {
                        "success": True,
                        "source": url,
                        "count": len(data),
                        "cached": True,
                    }
            except Exception as e:  # noqa: BLE001 - report, keep cache
                last_error = str(e)
                continue
        return {
            "success": False,
            "source": self.source,
            "count": len(self.entries),
            "error": last_error if "last_error" in locals() else "no live source",
            "note": "Using cached copy; nexus-agi.com did not answer from this computer on 2026-12-09.",
        }

    # -- lookup ----------------------------------------------------------
    def all(self) -> List[Dict[str, Any]]:
        return list(self.entries)

    def get(self, entry_id: str) -> Optional[Dict[str, Any]]:
        for e in self.entries:
            if e.get("id") == entry_id or e.get("name") == entry_id:
                return e
        return None

    def search(self, query: str, safe_only: bool = True) -> List[Dict[str, Any]]:
        q = query.lower()
        out = []
        for e in self.entries:
            if safe_only and str(e.get("status", "")).lower() not in SAFE_STATUSES:
                continue
            hay = " ".join(
                [
                    str(e.get("name", "")),
                    str(e.get("id", "")),
                    str(e.get("endpoint", "")),
                    " ".join(e.get("capabilities", []) or []),
                    str(e.get("notes", "")),
                ]
            ).lower()
            if q in hay:
                out.append(e)
        return out

    def by_capability(self, capability: str, safe_only: bool = True) -> List[Dict[str, Any]]:
        cap = capability.lower()
        out = []
        for e in self.entries:
            if safe_only and str(e.get("status", "")).lower() not in SAFE_STATUSES:
                continue
            if cap in [c.lower() for c in (e.get("capabilities") or [])]:
                out.append(e)
        return out

    def by_auth(self, method: str) -> List[Dict[str, Any]]:
        return [
            e
            for e in self.entries
            if ((e.get("auth") or {}).get("method") == method)
        ]

    def no_key_needed(self) -> List[Dict[str, Any]]:
        """Entries usable with no credentials at all (auth none)."""
        return self.by_auth("none")

    def stats(self) -> Dict[str, Any]:
        return {
            "total": len(self.entries),
            "source": self.source,
            "status": dict(Counter(str(e.get("status")) for e in self.entries)),
            "auth": dict(
                Counter(
                    str((e.get("auth") or {}).get("method"))
                    for e in self.entries
                )
            ),
            "capabilities": dict(
                Counter(
                    c
                    for e in self.entries
                    for c in (e.get("capabilities") or [])
                ).most_common(25)
            ),
            "local_endpoints_file": str(LOCAL_ENDPOINTS_PATH),
            "local_endpoint_groups": list(self.local_endpoints.keys()),
        }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Nexus AGI Directory")
    p.add_argument("--refresh", action="store_true", help="Try live sources")
    p.add_argument("--search", metavar="TEXT")
    p.add_argument("--capability", metavar="CAP")
    p.add_argument("--stats", action="store_true")
    args = p.parse_args()

    d = NexusDirectory()
    if args.refresh:
        print(d.refresh())
    if args.stats:
        print(json.dumps(d.stats(), indent=2))
    if args.search:
        for e in d.search(args.search)[:10]:
            print(f"- {e.get('name')} | {e.get('endpoint')} | {e.get('status')} | auth={(e.get('auth') or {}).get('method')}")
    if args.capability:
        for e in d.by_capability(args.capability)[:10]:
            print(f"- {e.get('name')} | {e.get('endpoint')} | {e.get('status')}")
    if not any([args.refresh, args.stats, args.search, args.capability]):
        print(f"{len(d.entries)} directory entries loaded from {d.source}")
        print(f"No-key entries: {len(d.no_key_needed())}")
