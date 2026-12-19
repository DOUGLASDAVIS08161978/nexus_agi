# NEXUS Iteration 16 — Muse Ember and bounded orchestration

## Changes
- Added a credential-at-runtime client for Meta Model API Responses endpoint.
- Uses documented Muse Ember 1.1 by default; Muse Ember 1.0 is also accepted.
- Added bounded task envelopes and orchestration. No model-generated code execution or tool grants.
- Context is marked untrusted; budgets are enforced; audit events store a SHA-256 fingerprint and metadata, not prompts.
- Added deterministic offline simulation and mock-based tests.

## Secrets
Set EMBER_API_KEY only in a protected runtime secret store. Never put it in source, examples, shell history, CI logs, or GitHub Actions output. Revoke/rotate any key pasted into chat before live testing. Errors omit response bodies and credentials.

## Verification
Run from repository root:
`python -m unittest vendor_research.test_meta_muse_ember vendor_research.test_agent_runtime -v`
`python vendor_research/simulate_agent_runtime.py`

Expected offline results: 12 tests pass; simulation passes 3/3 fixture cases. These validate request construction, parsing, redaction, budgets, and orchestration—not live API access or model capability.

## Next iteration
1. Add a user-run live smoke test with secret input kept outside CI.
2. Add JSON-schema task outputs and validation.
3. Add bounded retry/backoff for transient failures, plus latency/token/cost telemetry without prompt logging.
4. Build held-out benchmarks, injection tests, calibration, and ablations.
5. Require human approval before tool execution or code changes.

## Official documentation
- https://dev.meta.ai/docs/muse-ember
- https://dev.meta.ai/docs/protocols/responses
- https://dev.meta.ai/docs/choose-a-model
