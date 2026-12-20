# External LLM configuration

NEXUS exposes a provider-neutral, OpenAI-compatible chat-completions adapter.

## Configure

Set these in the deployment platform's secret/environment configuration:

- `NEXUS_LLM_BASE_URL`: provider's documented HTTPS API base URL (without the `/chat/completions` suffix).
- `NEXUS_LLM_MODEL`: exact model identifier assigned by the provider.
- `EMBER_API_KEY`: API credential, stored only in the secret manager.

The adapter defaults to no provider endpoint or model identifier. This is intentional: the exact Meta Ember API endpoint, model name, authentication scheme and compatibility have not yet been verified. Do not guess these values. If Meta Ember does not expose an OpenAI-compatible Chat Completions API, implement a separate adapter against its official API documentation rather than changing endpoints speculatively.

## Security

- Never paste API keys into chat, source files, issues, pull requests, commit messages or logs.
- Use a dedicated key with minimum required permissions and spending limits.
- Keep the key only in a runtime secret store.
- Rotate and revoke it if exposed.
- The adapter exposes text generation only. It does not provide shell, filesystem, GitHub write, deployment or autonomous tool permissions.
- Do not enable untrusted retrieved text as system instructions.
- Review provider data-retention and training settings before sending private project data.

## Minimal smoke test

After official endpoint/model details and secrets are configured, call `OpenAICompatibleClient().generate("Reply with: NEXUS connected")` from a controlled test environment. This is not run during CI because CI must not require a live paid API credential.
