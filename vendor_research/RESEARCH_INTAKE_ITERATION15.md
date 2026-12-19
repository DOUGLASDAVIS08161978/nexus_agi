# Research intake — Iteration 15

Date: 2026-12-19. Target: NEXUS AGI / OMEGA. This is a targeted survey, not an exhaustive crawl.

## GitLab: persistent memory and agent safety

### ncz-os/mnemos — https://gitlab.com/ncz-os/mnemos
License: Apache-2.0, verified from repository LICENSE. Inspected README, retrieval-weight rules and limits, memory prompt-injection defense, provenance stamping/verification, MCP memory handlers, and repository structure.
Useful patterns: bounded numeric parsing, pure transition rules, server-stamped provenance, fail-closed verification, untrusted-memory framing, explicit namespace/authentication scope.
Decision: added a small clean-room untrusted-memory framing helper and context-scoped retrieval tests. No upstream Mnemos source is copied. Wholesale import is not justified: it brings a broad service/deployment footprint including databases, API services, brokers, migrations and operational assumptions.

### ch-arslanahmad/pods — https://gitlab.com/ch-arslanahmad/pods
MCP-native memory server. No clear repository license was verified; no code copied.

### Other GitLab search
Sentrux is hosted on GitHub, and was independently inspected there. Other title/description matches were not treated as technical evidence without source/license review.

## GitHub: architecture feedback

### sentrux/sentrux — https://github.com/sentrux/sentrux
License: MIT, verified from LICENSE. Inspected README, Cargo workspace, architecture report/baseline implementation, rules checks and MCP session-start pattern.
Useful patterns: graph structural metrics, baseline snapshots, regression gates and measurement-feedback loops.
Decision: added a clean-room Python dependency-graph analyzer and baseline comparator. No upstream Rust source is copied; the original is a Rust workspace with tree-sitter parsing and GUI dependencies.

## Hugging Face: contextual memory and world models

### Seattleyrz/CAME-Bench — https://huggingface.co/datasets/Seattleyrz/CAME-Bench
License: MIT (dataset card). Inspected README, schema, sample layout, codec and usage guide.
Useful patterns: partitioned turns, evolving facts, referential ambiguity, four question families (revision, factual recall, multi-hop reasoning, synthesis), Recall@k and reciprocal-rank evaluation.
Decision: added original synthetic partition-aware fixtures and metrics. No dataset rows or upstream benchmark code copied. The dataset's codec explicitly describes XOR/SHA-256 repeated-keystream obfuscation as not cryptographic security; do not use it to protect secrets.

### Qwen/Qwen-AgentWorld-35B-A3B — https://huggingface.co/Qwen/Qwen-AgentWorld-35B-A3B
Apache-2.0 model card; approximately 69.3 GB stored weights. Recorded as a possible future environment-model backend. No weights copied pending runtime, benchmark and compute validation.

### sai-org/dream-rsi-circle-packing — https://huggingface.co/sai-org/dream-rsi-circle-packing
Apache-2.0 license tag. Catalogued as an exploratory research artifact; no code or weights copied.

### leeroy-jankins/OWASP-Agentic-AI-Threats — https://huggingface.co/datasets/leeroy-jankins/OWASP-Agentic-AI-Threats
CC-BY-SA-4.0. Threat categories informed the security checklist only. No dataset contents copied; redistribution or training use requires separate attribution/share-alike review.

## Implemented

- `DependencyGraph`: bounded directed graph; iterative SCC analysis, cycle/self-loop counts, depth, fan-in/out, isolated nodes and edge density.
- `ArchitectureBaseline`: structural regression comparison against a captured snapshot. No universal architecture score.
- `ContextualMemoryIndex`: bounded, partition-scoped retrieval for repeated entities and changing facts.
- `evaluate_memory`: synthetic Recall@k and MRR.
- `frame_untrusted_memory`: labels retrieved content as reference data. This is not a security boundary.

## Limits

Tests use original synthetic fixtures, not CAME-Bench results. The graph analyzer consumes supplied edges and does not parse source repositories. Retrieval uses token overlap and recency tie-breaking, not learned embeddings or STITCH. No upstream code, dataset rows, model weights or binaries were copied in this iteration. Nothing here establishes AGI, ASI, consciousness or subjective experience.
