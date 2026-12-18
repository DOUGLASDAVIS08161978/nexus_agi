# Bounded Adaptive Agent

This package adds a self-contained adaptive optimizer and an ARIA/Lantern-
inspired persistence layer to Nexus AGI. It keeps the original Node.js ARIA
and Lantern sources untouched and does not claim subjective experience.

The integration supports bounded optimization, missions and milestones,
evidence-backed hypotheses, an auditable journal, reviewed commitments,
consent-gated notes and session handoffs, and local context export. Model
state-changing requests are queued for explicit host approval. Proposed code
is stored as text and is never applied or executed.

The package intentionally excludes general shell access, dynamically created
tools, arbitrary code execution, and remote VM execution. Its modules use the
Python standard library only.

Run the focused tests from the repository root:

```bash
python -m unittest -v adaptive_agent.test_aria_integration
```

The state store uses SQLite. Pass the same database path to
`MetacognitiveOptimizer` and `ARIAAdaptiveSystem` to keep their records
together; each component owns a separate schema.
