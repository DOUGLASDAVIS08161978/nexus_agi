"""Opt-in periodic refresh of the official Nexus AGI Directory seed metadata.

Only the fixed official seed document is fetched. Its entries are staged as
untrusted metadata by DirectoryCatalog; discovered endpoints are never called,
credentials are not read or sent, and nothing is auto-installed or activated.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Optional

from nexus_agi.directory_catalog import DirectoryCatalog, DirectoryError
from nexus_agi.supervised_service import ServiceConfig, SupervisedServiceLoop


class DirectoryRefreshService:
    """Refresh official directory metadata on an explicit, stoppable schedule."""

    def __init__(self, catalog: DirectoryCatalog, interval_seconds: float = 3600,
                 max_cycles: Optional[int] = None, stop_event: Optional[threading.Event] = None) -> None:
        self.catalog = catalog
        self._last_refresh: Optional[Dict[str, Any]] = None
        self._loop = SupervisedServiceLoop(
            self._refresh_once,
            ServiceConfig(interval_seconds=interval_seconds, max_cycles=max_cycles),
            stop_event=stop_event,
        )

    def _refresh_once(self) -> Dict[str, int]:
        """Fetch only the compiled-in official source and stage validated metadata."""
        self._last_refresh = self.catalog.fetch_official_seeds()
        return dict(self._last_refresh)

    def run(self) -> Dict[str, Any]:
        """Run until stopped or max_cycles is reached; first refresh is immediate."""
        return self._loop.run()

    def stop(self) -> None:
        self._loop.stop()

    def status(self) -> Dict[str, Any]:
        return {**self._loop.status(), "last_refresh": self._last_refresh,
                "activation_policy": "human-reviewed mapping to local capability",
                "remote_endpoint_execution": False}


__all__ = ["DirectoryRefreshService"]
