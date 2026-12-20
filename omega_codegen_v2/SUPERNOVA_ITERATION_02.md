# SUPERNOVA Iteration 2 — Mutation Lab

This iteration adds a deterministic mutation-campaign coordinator to the
existing OMEGA Codegen v2 verification track.

## New capability

`omega_codegen_v2/supernova/mutation_lab.py`:
- Applies one exact, uniquely anchored source mutation per disposable workspace.
- Rejects traversal paths, symlink targets, ambiguous anchors, duplicate IDs,
  symlink-containing source trees, and oversized workspaces.
- Delegates execution to a caller-supplied isolated runner. The module itself
  does not execute candidate code or choose a shell command.
- Separates killed mutants, surviving mutants, and infrastructure errors.
- Calculates mutation score only over valid mutants; infrastructure failures
  are never counted as successful kills.
- Emits a machine-readable JSON report.

## Safety and scientific controls

The runner callback MUST execute the independent evaluator inside a disposable,
network-disabled sandbox/container. Do not pass secrets into that environment.
Do not run untrusted generated patches directly on the host. Mutation campaigns
must target a disposable copy and never alter the source checkout.

A surviving valid mutant is a test-suite weakness. A mutant that cannot be
applied is invalid and excluded from the denominator. A runner crash or sandbox
failure is an infrastructure error and is reported separately.

## Tests

Run from the repository root:

```bash
python -m unittest omega_codegen_v2.tests.test_supernova_mutation_lab -v
```

The tests use a deterministic fake runner to test orchestration only. They do
not claim Docker execution or benchmark performance.

## Next evaluation lane

After this coordinator is integrated with the repository's pinned sandbox
runner, run a small mutation corpus against the independent verification
suite, archive the report, and track mutation score over revisions. Only then
consider SWE-bench Verified tasks, with repository-level holdout separation
and published task-set provenance.
