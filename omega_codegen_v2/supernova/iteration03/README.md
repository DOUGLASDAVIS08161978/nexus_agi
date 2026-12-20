# SUPERNOVA — Iteration 3: Open-Ended Evolution Archive

This iteration adds a multi-objective evolutionary archive and deterministic
strategy-selection baseline to Nexus AGI.

## Research inspiration

- Darwin Gödel Machine: https://github.com/kew-lab/darwin-godel-machine
- SWE-agent: https://github.com/SWE-agent/SWE-agent
- SWE-bench Verified: https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified
- SWE-bench Pro: https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro

These projects are references, not code copied into this repository. Review
licenses, provenance, pinned commits and dependency security before any reuse.

## Architecture

1. A generator proposes a patch in a disposable worktree.
2. A primary evaluator runs project tests.
3. A separate verifier runs independent tests on a fresh holdout.
4. Provenance and security gates are checked.
5. Only eligible candidates enter the archive.
6. Pareto ranking preserves candidates that trade off quality, generalization,
   maintainability, security and efficiency.
7. UCB1 selects among registered strategies; its evaluator remains fixed.
8. Human approval and rollback remain external to the optimizer.

The core archive never executes candidate code and cannot edit evaluator policy.
Do not run generated code on a developer workstation or inside the dashboard.
Use an ephemeral, least-privilege sandbox with no secrets and default-deny
network access for real patch execution.

## Run tests

```bash
python -m pip install pytest
python -m pytest -q
```

## Limitations

This is a research component, not a state-of-the-art claim. It does not train
foundation models, prove AGI, or autonomously deploy code. The current archive
is in-memory; persistent signed event storage and benchmark adapters are
separate follow-up tasks. Benchmark scores must be reported with exact dataset
revision, task split, model, prompt, tools, budget and evaluator version.
