"""Provider-neutral OpenAI-compatible chat-completions client.

The exact Meta Ember endpoint and model identifier must come from its provider
documentation/account. Configure NEXUS_LLM_BASE_URL, NEXUS_LLM_MODEL and
EMBER_API_KEY at runtime. No credential is stored in source or sent to logs.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Protocol


class LLMError(RuntimeError):
    """Credential-redacted model client error."""


class ChatModel(Protocol):
    def generate(self, prompt: str, *, system: str | None = None,
                 max_output_tokens: int = 1024) -> str: ...


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    base_url: str
    model: str
    timeout_seconds: float = 45.0
    max_prompt_chars: int = 100_000
    max_output_tokens: int = 4096

    def __post_init__(self):
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("base_url must be an HTTPS URL")
        if parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain query or fragment")
        if not self.model.strip():
            raise ValueError("model identifier is required")
        if not 1 <= self.timeout_seconds <= 180:
            raise ValueError("timeout_seconds must be between 1 and 180")
        if not 1 <= self.max_prompt_chars <= 1_000_000:
            raise ValueError("max_prompt_chars must be between 1 and 1000000")
        if not 1 <= self.max_output_tokens <= 8192:
            raise ValueError("max_output_tokens must be between 1 and 8192")


class OpenAICompatibleClient:
    def __init__(self, api_key: str | None = None,
                 config: OpenAICompatibleConfig | None = None):
        if config is None:
            base_url = os.environ.get("NEXUS_LLM_BASE_URL", "").strip().rstrip("/")
            model = os.environ.get("NEXUS_LLM_MODEL", "").strip()
            if not base_url or not model:
                raise LLMError(
                    "Set NEXUS_LLM_BASE_URL and NEXUS_LLM_MODEL from the provider's official API documentation."
                )
            config = OpenAICompatibleConfig(base_url=base_url, model=model)
        self.config = config
        key = api_key if api_key is not None else (
            os.environ.get("EMBER_API_KEY") or os.environ.get("NEXUS_LLM_API_KEY")
        )
        if not key or not key.strip():
            raise LLMError("Missing API credential. Set EMBER_API_KEY in the runtime secret store.")
        self._api_key = key.strip()

    def generate(self, prompt: str, *, system: str | None = None,
                 max_output_tokens: int = 1024) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty text")
        if len(prompt) > self.config.max_prompt_chars:
            raise ValueError("prompt exceeds configured character limit")
        if not 1 <= max_output_tokens <= self.config.max_output_tokens:
            raise ValueError("max_output_tokens exceeds configured budget")
        messages = []
        if system:
            if len(system) > self.config.max_prompt_chars:
                raise ValueError("system instruction exceeds configured character limit")
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_output_tokens,
            "stream": False,
        }
        endpoint = self.config.base_url + "/chat/completions"
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                raw = response.read(2_000_000)
        except urllib.error.HTTPError as exc:
            raise LLMError(f"LLM provider returned HTTP {exc.code}") from None
        except urllib.error.URLError:
            raise LLMError("LLM provider connection failed") from None
        except TimeoutError:
            raise LLMError("LLM provider request timed out") from None
        try:
            data = json.loads(raw.decode("utf-8"))
            answer = data["choices"][0]["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError):
            raise LLMError("LLM provider returned an unsupported response shape") from None
        if not isinstance(answer, str) or not answer.strip():
            raise LLMError("LLM provider response contained no text")
        return answer.strip()
