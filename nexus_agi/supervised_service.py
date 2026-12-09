"""Opt-in, supervised service loop for explicitly configured Nexus work.

This component provides availability while the host process is running. It
cannot guarantee continuous uptime: supervisors, hosts, and networks can fail.
It never invents goals, launches itself, hides, bypasses shutdown, or restarts
its own process. Callers provide the single cycle callback and may stop it at
any time through ``stop()`` or a ``threading.Event``.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


class ServiceLoopError(ValueError):
    """Invalid service loop configuration."""


@dataclass(frozen=True)
class ServiceConfig:
    interval_seconds: float = 60.0
    max_cycles: Optional[int] = None
    max_backoff_seconds: float = 300.0
    backoff_factor: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.interval_seconds, bool) or not isinstance(self.interval_seconds, (int, float)) or not math.isfinite(float(self.interval_seconds)) or self.interval_seconds < 1:
            raise ServiceLoopError("interval_seconds must be finite and at least 1 second")
        if self.max_cycles is not None and (isinstance(self.max_cycles, bool) or not isinstance(self.max_cycles, int) or self.max_cycles < 1):
            raise ServiceLoopError("max_cycles must be a positive integer or None")
        if isinstance(self.max_backoff_seconds, bool) or not isinstance(self.max_backoff_seconds, (int, float)) or not math.isfinite(float(self.max_backoff_seconds)) or self.max_backoff_seconds < 1:
            raise ServiceLoopError("max_backoff_seconds must be finite and at least 1 second")
        if isinstance(self.backoff_factor, bool) or not isinstance(self.backoff_factor, (int, float)) or not math.isfinite(float(self.backoff_factor)) or self.backoff_factor < 1:
            raise ServiceLoopError("backoff_factor must be finite and at least 1")


class SupervisedServiceLoop:
    """Run an injected unit of work repeatedly while explicitly enabled.

    ``cycle`` is called serially, never concurrently. Exceptions are recorded
    as failed cycles and use capped exponential backoff. An external stop event
    is honored during waits and between cycles. Set ``max_cycles`` for bounded
    deployments; ``None`` means keep running until stopped by the operator.
    """

    def __init__(self, cycle: Callable[[], Any], config: Optional[ServiceConfig] = None,
                 stop_event: Optional[threading.Event] = None) -> None:
        if not callable(cycle):
            raise ServiceLoopError("cycle must be callable")
        self.cycle = cycle
        self.config = config or ServiceConfig()
        self.stop_event = stop_event or threading.Event()
        self._lock = threading.Lock()
        self._started_at: Optional[float] = None
        self._cycles = 0
        self._successes = 0
        self._failures = 0
        self._last_error: Optional[str] = None
        self._last_result: Any = None
        self._state = "stopped"

    def stop(self) -> None:
        """Request a prompt, graceful stop; safe to call from another thread."""
        self.stop_event.set()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            uptime = max(0.0, time.monotonic() - self._started_at) if self._started_at else 0.0
            return {
                "state": self._state,
                "uptime_seconds": round(uptime, 3),
                "cycles": self._cycles,
                "successes": self._successes,
                "failures": self._failures,
                "last_error": self._last_error,
                "last_result": self._last_result,
                "max_cycles": self.config.max_cycles,
                "shutdown_supported": True,
                "self_restart": False,
            }

    def run(self) -> Dict[str, Any]:
        """Run synchronously until stopped or the optional cycle limit is reached."""
        with self._lock:
            if self._state == "running":
                raise ServiceLoopError("service loop is already running")
            self._state = "running"
            self._started_at = time.monotonic()
        consecutive_failures = 0
        try:
            while not self.stop_event.is_set():
                if self.config.max_cycles is not None and self._cycles >= self.config.max_cycles:
                    break
                try:
                    result = self.cycle()
                except Exception as exc:
                    consecutive_failures += 1
                    with self._lock:
                        self._cycles += 1
                        self._failures += 1
                        self._last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                    delay = min(
                        float(self.config.max_backoff_seconds),
                        float(self.config.interval_seconds) * self.config.backoff_factor ** min(consecutive_failures - 1, 16),
                    )
                else:
                    consecutive_failures = 0
                    with self._lock:
                        self._cycles += 1
                        self._successes += 1
                        self._last_error = None
                        self._last_result = repr(result)[:500]
                    delay = float(self.config.interval_seconds)
                if self.stop_event.wait(delay):
                    break
        finally:
            with self._lock:
                self._state = "stopped"
        return self.status()


__all__ = ["ServiceConfig", "ServiceLoopError", "SupervisedServiceLoop"]
