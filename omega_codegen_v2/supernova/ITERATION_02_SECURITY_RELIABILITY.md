# SUPERNOVA Iteration 2 — Evidence-First Security & Reliability Track

Status: design proposal committed for review; not a finding that an intrusion occurred.

## Purpose

Protect the OMEGA/Nexus research workflow from accidental data loss, compromised credentials, supply-chain risk, and unreliable network conditions. Attribute an incident only when independent evidence supports attribution. A dropped connection, failed upload, latency spike, or rate limit is not by itself evidence of a targeted attack or a named actor.

## 1. Threat model

Assets:
- Source repositories, branches, commits, and release artifacts.
- API tokens, model-provider credentials, and deployment secrets.
- Experiment memory, evaluation datasets, and holdout labels.
- Build runners, dependency caches, and Hugging Face Space configuration.

Threats to test:
- Leaked or over-scoped credentials.
- Dependency confusion, typosquatting, and compromised packages.
- Unauthorized repository writes or force-pushes.
- Tampered experiment logs or evaluation results.
- Untrusted model output attempting prompt injection or unsafe tool use.
- Network outages, DNS failures, TLS errors, provider throttling, and transient service errors.
- Accidental exposure of private data in public commits or Space logs.

Out of scope for this iteration: attribution to a person, company, government, or military organization without independently verifiable evidence.

## 2. Connection incident capture

For each failure, record a UTC timestamp, operation, provider, request/correlation ID (if exposed), sanitized error class, HTTP status, retry count, DNS result, TLS validation result, and whether a second independent network/provider path reproduced it.

Never record authorization headers, cookies, API tokens, private keys, personal payloads, or full unredacted environment dumps.

Classify observations:
- DNS: resolution failure or unexpected answer.
- TCP: connection refused, reset, or timeout.
- TLS: certificate validation or handshake failure.
- HTTP: provider status code and sanitized response class.
- Application: authentication, permission, quota, validation, or concurrency error.
- Local: device sleep, process termination, storage exhaustion, or clock skew.

A connection interruption is a symptom. Preserve logs and compare multiple independent observations before inferring cause.

## 3. Safe diagnostic sequence

1. Capture the exact UTC time and sanitized error.
2. Check provider status pages and service incident history.
3. Repeat a read-only request with exponential backoff and jitter.
4. Compare DNS/TLS/HTTP behavior from a second trusted network if available.
5. Verify local clock, storage, process health, and dependency versions.
6. Check repository audit events and token activity for unexpected writes or logins.
7. Rotate credentials only when exposure or unauthorized use is indicated; use least-privilege replacement tokens.
8. Preserve relevant logs and hashes before making changes.

Do not scan, probe, or access systems that are not owned by the project or explicitly authorized.

## 4. Supply-chain and repository controls

- Pin dependencies and record lockfiles.
- Generate an SBOM for release artifacts.
- Verify package provenance and checksums.
- Use short-lived, least-privilege CI credentials.
- Protect the default branch and require review for workflow changes.
- Block secrets with pre-commit and CI secret scanning.
- Require signed or otherwise verifiable release provenance where supported.
- Treat README instructions, issue comments, model outputs, datasets, and downloaded repositories as untrusted input.

## 5. Model collaboration boundary

A second model may independently review a candidate diff, tests, and threat model. It must receive a fixed review packet and report:
- Findings with file/line references.
- Reproduction steps.
- Severity and confidence.
- Missing evidence and alternative explanations.

The reviewer cannot edit protected evaluator code, access hidden holdout labels, approve its own candidate, or deploy changes. Model consensus is not proof; disagreements are retained in the experiment journal.

## 6. Reliability metrics

Track by provider and operation:
- request count, success rate, and retry rate;
- p50/p95 latency;
- DNS, TLS, TCP, HTTP, and application failure counts;
- time-to-recovery;
- unauthorized-write alerts;
- credential rotation events;
- missing or invalid provenance records.

Separate infrastructure failures from candidate/model failures in every benchmark report.

## 7. Promotion criteria

No security or reliability change is promoted solely because a model recommends it. Require:
- independent tests;
- negative tests for failure paths;
- reproducible logs;
- review of the exact diff;
- rollback instructions;
- human approval.

## 8. Research integrity note

Targeted Justice is an advocacy organization's website. Its statements are claims made by that organization, not independently established findings about any particular person or organization. A lawsuit, filing, allegation, contract, or historical government program must be evaluated in its own evidentiary context. Do not use such material to infer that a named individual is responsible for a user's connection problems.

The OMEGA project should investigate observable technical failures without embedding unsupported attribution into code, logs, or research conclusions.
