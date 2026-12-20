"""Safe, environment-backed routing for OpenAI-compatible model providers.

This module deliberately does not store credentials, make network requests, or
accept arbitrary endpoint URLs. It returns a minimal client configuration for
an existing HTTP client. Callers must keep the returned api_key in memory only
and must never log or serialize it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key_env: str
    model_env: str


PROVIDERS: Mapping[str, Provider] = {
    "openai": Provider("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", "OMEGA_OPENAI_MODEL"),
    "groq": Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "OMEGA_GROQ_MODEL"),
    "together": Provider("together", "https://api.together.xyz/v1", "TOGETHER_API_KEY", "OMEGA_TOGETHER_MODEL"),
    "openrouter": Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OMEGA_OPENROUTER_MODEL"),
    "huggingface": Provider("huggingface", "https://router.huggingface.co/v1", "HF_TOKEN", "OMEGA_HF_MODEL"),
}


class ProviderConfigurationError(ValueError):
    """Raised when a provider is unknown or required configuration is absent."""


def available_providers(environ: Mapping[str, str] | None = None) -> list[str]:
    """Return configured provider names without exposing credentials."""
    env = os.environ if environ is None else environ
    return sorted(
        name for name, provider in PROVIDERS.items()
        if env.get(provider.api_key_env) and env.get(provider.model_env)
    )


def build_provider_config(
    name: str, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Build an ephemeral client config; never persist or print the api_key."""
    env = os.environ if environ is None else environ
    provider = PROVIDERS.get(name.strip().lower())
    if provider is None:
        raise ProviderConfigurationError(f"Unsupported provider: {name!r}")
    api_key = env.get(provider.api_key_env, "").strip()
    model = env.get(provider.model_env, "").strip()
    if not api_key:
        raise ProviderConfigurationError(f"Missing environment variable {provider.api_key_env}")
    if not model:
        raise ProviderConfigurationError(f"Missing environment variable {provider.model_env}")
    return {
        "provider": provider.name,
        "base_url": provider.base_url,
        "model": model,
        "api_key": api_key,
    }


def redact_config(config: Mapping[str, str]) -> dict[str, str]:
    """Safe diagnostic representation suitable for logs and dashboards."""
    return {key: ("[REDACTED]" if key.lower() in {"api_key", "authorization", "token"} else value)
            for key, value in config.items()}
