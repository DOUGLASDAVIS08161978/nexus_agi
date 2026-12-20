# OMEGA Provider Router

This adapter adds a small, auditable provider-selection layer inspired by the
multi-model API gateway ecosystem. The referenced `terobox/ChatGPT-API-Faucet`
repository is a Next.js frontend for a third-party API-credit faucet; it is not
an inference gateway library. We therefore reuse the integration pattern
(multiple model choices behind one UI/configuration surface), not its faucet
business logic, account system, or any third-party credentials.

## Supported OpenAI-compatible endpoints

| Provider | Base URL | Environment variables |
|---|---|---|
| OpenAI | `https://api.openai.com/v1` | `OPENAI_API_KEY`, `OMEGA_OPENAI_MODEL` |
| Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY`, `OMEGA_GROQ_MODEL` |
| Together | `https://api.together.xyz/v1` | `TOGETHER_API_KEY`, `OMEGA_TOGETHER_MODEL` |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY`, `OMEGA_OPENROUTER_MODEL` |
| Hugging Face | `https://router.huggingface.co/v1` | `HF_TOKEN`, `OMEGA_HF_MODEL` |

The module returns configuration only; the caller supplies its chosen HTTP
client. It does not send requests, spend credits, or write secrets to memory.
Endpoint URLs are fixed in source to prevent arbitrary URL/SSRF configuration.

## Example

```python
from omega_codegen_v2.providers.provider_router import (
    available_providers, build_provider_config, redact_config
)

print("Configured:", available_providers())
config = build_provider_config("groq")
# Pass config["base_url"], config["model"], and config["api_key"] to your
# OpenAI-compatible client. Do not log config; use redact_config(config).
print(redact_config(config))
```

## Safety and operational notes

- Put credentials in the runtime's secret manager or environment, never in Git.
- Use separate, low-quota keys for experiments.
- Add request timeouts, per-run budgets, and provider-specific rate limits in
  the calling layer.
- Do not route sensitive user data to a provider without an explicit data policy.
- A provider response is an untrusted candidate, not approval to execute code.
- The independent test suite and human promotion gate remain authoritative.

Run tests from the repository root:

```bash
python -m unittest omega_codegen_v2.tests.test_provider_router -v
```
