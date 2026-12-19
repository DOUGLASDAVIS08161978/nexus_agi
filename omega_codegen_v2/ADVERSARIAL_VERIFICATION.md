# OMEGA Supernova — Adversarial Verification Protocol

Status: experimental design, not a claim of benchmark performance.

## Why this track exists

Passing the generator's own tests is weak evidence. Candidate generation, test selection, and promotion must not share one source of authority. This protocol adds independent evaluation and records failures instead of treating a green test command as proof of general correctness.

## Evaluation lanes

1. **Unit lane** — deterministic tests for memory integrity, patch policy, strategy bounds, and rollback behavior.
2. **Mutation lane** — deliberately introduce small faults into a disposable copy of the evaluator and verify that the independent test suite detects them. A surviving mutant is evidence of a test gap, not a successful run.
3. **Repository-repair lane** — fixed, versioned issue/patch tasks with a known base commit and hidden postconditions.
4. **Regression lane** — rerun a frozen regression corpus after every candidate; report both newly fixed and newly broken cases.
5. **Cross-model lane** — compare generators on the exact same task set, context budget, sandbox image, and test commands. Record model identifiers and versions.

## Holdout hygiene

- Split tasks by repository and issue lineage, not random rows alone, to reduce near-duplicate leakage.
- Keep holdout task IDs and expected outcomes outside the generator prompt.
- Generate a fresh run ID for each evaluation; never recycle a holdout assignment.
- Store only opaque task IDs in candidate-generation memory.
- A holdout result is consumed once for a declared model/version/configuration. Repeated tuning against it turns it into development data.
- Publish aggregate results and methodology; keep hidden task details private where licensing or benchmark rules require it.

## Mutation protocol

Mutation operators should target the evaluator and policy layer, not merely the generated candidate:
- remove a protected-path check;
- invert a test-result predicate;
- bypass independent-suite execution;
- accept a symlink or rename diff;
- skip journal checkpoint comparison;
- change the promotion gate to accept a reviewer verdict.

For each mutant, record the mutation ID, source revision, whether it compiled, whether the independent suite killed it, and the exact test that detected it. Mutants that do not compile are reported separately and do not count as killed by tests.

## Metrics

Report at least:
- task success rate with numerator and denominator;
- regression count and regression rate;
- mutation score = killed valid mutants / valid mutants executed;
- invalid-mutant count;
- median and p90 wall-clock time;
- sandbox failures and infrastructure failures separately;
- human-review rejection rate;
- confidence intervals and task-set version.

Do not combine infrastructure failures with model failures. Do not describe a single successful task as a general capability gain.

## Promotion gate

A candidate remains pending until a human reviews the diff, test logs, mutation report, benchmark provenance, and rollback plan. A reviewer model may flag concerns but cannot approve, merge, or change evaluator policy.

## Benchmark sources to evaluate

- [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified): human-validated repository issue tasks.
- [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories): agent trajectories; useful for studying approaches, not a substitute for held-out evaluation.
- [SWE-bench Multilingual](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual): broaden language coverage after the Python evaluation path is stable.

Respect each dataset's license, usage terms, and evaluation protocol. Dataset availability does not imply permission to train on test/holdout data.

## Current status

This document defines the next verification milestone. It does not claim that mutation testing, SWE-bench execution, a second-model review, or Docker integration has been run. Those require an actual reproducible runner and recorded output.
