"""Secure Meta Model API client for Muse Ember; secrets are runtime-only."""
from __future__ import annotations
from dataclasses import dataclass
import json, os, urllib.error, urllib.request
API_URL = "https://api.meta.ai/v1/responses"
DEFAULT_MODEL = "muse-ember-1.1"
class MuseEmberError(RuntimeError):
    """Redacted provider error."""
@dataclass(frozen=True)
class MuseEmberConfig:
    model: str = DEFAULT_MODEL
    timeout_seconds: float = 45.0
    max_input_chars: int = 100_000
    max_output_tokens: int = 4096
    def __post_init__(self):
        if self.model not in {"muse-ember-1.1", "muse-ember-1.0"}: raise ValueError("unsupported Muse Ember model")
        if not 1 <= self.timeout_seconds <= 180: raise ValueError("timeout must be between 1 and 180 seconds")
        if not 1 <= self.max_input_chars <= 1_000_000: raise ValueError("invalid input budget")
        if not 1 <= self.max_output_tokens <= 8192: raise ValueError("invalid output budget")
class MuseEmberClient:
    def __init__(self, api_key: str | None = None, config: MuseEmberConfig | None = None):
        self.config = config or MuseEmberConfig()
        key = api_key if api_key is not None else os.environ.get("MODEL_API_KEY") or os.environ.get("EMBER_API_KEY")
        if not key or not key.strip(): raise MuseEmberError("Missing credential; set MODEL_API_KEY (or EMBER_API_KEY) in a protected runtime secret store")
        self._key = key.strip()
    def generate(self, prompt: str, *, system: str | None = None, max_output_tokens: int = 1024) -> str:
        if not isinstance(prompt, str) or not prompt.strip(): raise ValueError("prompt must be non-empty")
        if len(prompt) > self.config.max_input_chars: raise ValueError("prompt exceeds input budget")
        if system and len(system) > self.config.max_input_chars: raise ValueError("system instruction exceeds input budget")
        if not 1 <= max_output_tokens <= self.config.max_output_tokens: raise ValueError("output token budget exceeded")
        payload = {"model": self.config.model, "input": prompt, "max_output_tokens": max_output_tokens}
        if system: payload["instructions"] = system
        req = urllib.request.Request(API_URL, data=json.dumps(payload).encode(), headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json", "Accept": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as response: raw = response.read(2_000_000)
        except urllib.error.HTTPError as exc: raise MuseEmberError(f"Meta Model API returned HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError): raise MuseEmberError("Meta Model API connection failed or timed out") from None
        try: data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError): raise MuseEmberError("Meta Model API returned invalid JSON") from None
        answer = data.get("output_text") if isinstance(data, dict) else None
        if not answer and isinstance(data, dict):
            parts = []
            for item in data.get("output", []):
                if isinstance(item, dict):
                    for block in item.get("content", []):
                        if isinstance(block, dict) and block.get("type") in {"output_text", "text"} and isinstance(block.get("text"), str): parts.append(block["text"])
            answer = "\n".join(parts)
        if not isinstance(answer, str) or not answer.strip(): raise MuseEmberError("Meta Model API response contained no supported text output")
        return answer.strip()
