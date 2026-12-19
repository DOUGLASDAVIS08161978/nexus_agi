# Nexus OMEGA — Chinese and Japanese AI research adapters

This package turns a few carefully selected research ideas into lightweight, auditable primitives that run without third-party dependencies.

## Features

- Language-stratified evaluation reports for English, Japanese, Chinese, and other language tags.
- Separate exact-reference and required-term metrics so format compliance is not hidden inside one score.
- Sealed holdout reporting that refuses to run until candidate selection is marked complete.
- Text-only evolutionary proposal ledger inspired by verifier-driven evolution research. Proposals require explicit human review before isolated evaluation; the package never executes generated code.
- SHA-256 receipts for deterministic evaluation and proposal snapshots.

## Run tests

```bash
python -m unittest -v asia_research.test_asia_research
```

## Limits

This is an evaluation/proposal harness, not an LLM, AGI, RL trainer, semantic evaluator, or model-serving stack. It includes no model weights or external datasets. See SOURCES.md for upstream projects, licenses, and adaptation boundaries.
