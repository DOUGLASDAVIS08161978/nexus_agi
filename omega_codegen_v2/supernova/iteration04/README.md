# SUPERNOVA Iteration 4 — Long-Horizon Improvement Lab

Iteration 4 adds two measurable research tracks on top of Iteration 3's evidence-gated Pareto archive:

1. **Mutation adequacy**: deterministic, labeled source mutations whose independent test outcomes are recorded. This is a lightweight harness, not a substitute for mutmut or cosmic-ray.
2. **Long-horizon maintainability (SWE-CI-inspired)**: track outcomes across successive repository revisions, detect regressions against previously passing tasks, and compute stability metrics.

## Safety boundaries
- This package does not execute generated code or run shell commands.
- Test execution remains external in a disposable, resource-limited sandbox.
- Model adapters are caller-supplied; no credentials or network access are embedded.
- Candidate ranking cannot alter evaluator policy or approve a promotion.
- Results are descriptive evidence, not proof of AGI or general capability.

See the tests for examples. Feed externally obtained test outcomes to RevisionLedger.record_revision(). For mutation experiments, mutate a temporary checkout, run independent tests externally, and pass the result to MutationCampaign.record().
