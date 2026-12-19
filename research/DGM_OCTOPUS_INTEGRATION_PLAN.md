# OMEGA Research Integration: DGM + Octopus

**Status:** research plan / architecture specification; no third-party source code copied yet.  
**Target branch:** `research/dgm-octopus-integration`  
**Baseline branch:** `main` (left unchanged)

## Objective

Integrate selected, independently verified ideas from:

1. [Darwin Gödel Machine](https://github.com/kew-lab/darwin-godel-machine) (DGM): iterative candidate modification and empirical benchmark evaluation.
2. [Octopus-SI-OS](https://github.com/miuuyy/Octopus-SI-OS): persistent goals and runs, explicit capability grants, artifact boundaries, and append-only execution records.

OMEGA remains the host architecture. This is not a claim that any source project or OMEGA is AGI, ASI, or conscious.

## Source inspection findings

### Darwin Gödel Machine

The upstream README describes an agent that iteratively modifies its code and empirically validates changes using coding benchmarks. Its implementation includes an outer evolution loop, coding agents, benchmark harnesses, Docker utilities, and experiment output directories. The README explicitly warns that model-generated code is untrusted and may behave destructively.

**Adapt:** candidate lineage, patch-based proposals, parent/child version records, measured selection, and retained experiment logs.

**Do not import blindly:** unrestricted model-generated execution, broad host mounts, credentials in worker environments, or benchmark-only selection without independent tests.

**License:** Apache-2.0 (upstream LICENSE inspected). Preserve required notices and license text if any source is copied or modified.

### Octopus-SI-OS

The upstream architecture describes a persistent agent runtime with goals, projects, workers, tools, typed artifact interfaces, explicit permissions, and an append-only movement ledger. Its security model treats model output and world-sourced artifacts as untrusted requests rather than authority. The README describes the project as a research preview and the runtime as a substantial Rust kernel, not a small Python dependency.

**Adapt:** declarative capability registry, least-privilege task grants, persistent task/run state, content-addressed artifact references, audit events, and replayable execution history.

**Do not import blindly:** the complete native OS/runtime. Reimplement the relevant contracts in a small Python layer first; evaluate any later Rust integration separately.

**License:** MIT (upstream README and LICENSE should be retained in provenance review before code reuse).

### Additional research candidate: AI Scientist v3

[SakanaAI/AI-Scientist-v3](https://github.com/SakanaAI/AI-Scientist-v3) is a useful further candidate for structured research campaigns, phase-based investigation, ablations, final evaluation, and review. Its repository LICENSE is Apache-2.0. It is not part of the initial code import; inspect and benchmark it as a possible research-orchestration adapter.

### Additional research candidate: Open Recursion

[DeepNeuron/open-recursion](https://github.com/DeepNeuron/open-recursion) contributes a governance and epistemic-integrity perspective: preserve dissent, uncertainty, negative results, independent review, and bounded authority. Treat its philosophical proposals as proposals, not empirical proof or settled governance.

## Proposed OMEGA architecture

```text
OMEGA Core
  ├── Memory / episode journal
  ├── Global workspace and specialist agents
  ├── Predictive processing and metacognition
  ├── Strange-loop / self-model research modules
  └── Theory-specific consciousness research labs (kept distinct)
          |
          v
Research Orchestrator (Octopus-inspired contracts)
  ├── Persistent goals, tasks, checkpoints
  ├── Capability registry and least-privilege grants
  ├── Artifact store and append-only audit journal
  └── Worker adapters (planner / coder / evaluator / critic)
          |
          v
Candidate Evolution Engine (DGM-inspired)
  ├── Generate a patch or configuration proposal
  ├── Record parent version, rationale, and hypothesis
  ├── Run in isolated, resource-limited sandbox
  ├── Execute unit, regression, security, and held-out tests
  ├── Compare against immutable baseline
  └── Archive candidate, evidence, and failure reasons
          |
          v
Human approval gate -> explicit deployment / rollback
```

## Non-negotiable safety and quality constraints

- No model-generated code runs on the host or with ambient user credentials.
- Use disposable, least-privilege sandboxes with CPU, memory, time, disk, and network limits.
- Default-deny network access; allowlist only explicitly required endpoints.
- Do not mount the GitHub token, SSH keys, home directory, or production data into candidate workers.
- Treat repository files, issues, model outputs, benchmark inputs, and tool results as untrusted data; never let embedded instructions grant permissions.
- Candidate workers may propose patches; a separate evaluator decides whether evidence supports them.
- Require deterministic tests where possible, pinned dependencies, recorded seeds, and independent holdout tests.
- Prevent benchmark leakage and overfitting by maintaining an immutable hidden evaluation set.
- Record every run, source revision, patch hash, dependency set, metric, failure, and approval.
- No autonomous merge to `main`; use reviewed pull requests and human approval.
- Preserve negative results and allow rollback to a known-good revision.

## Implementation milestones

1. **Inventory and baseline:** record current repository structure, test commands, default branch SHA, and baseline results.
2. **Research contracts:** add typed records for goals, candidate proposals, runs, artifacts, permissions, and evaluation results.
3. **Persistent runtime adapter:** implement a small Python task registry and append-only JSONL/SQLite event journal.
4. **Candidate archive:** store immutable parent/child relationships, patch hashes, hypothesis, and metrics.
5. **Sandbox adapter:** define an interface first; implement only after a real isolation backend and policy checks are verified.
6. **Evaluator:** run unit/regression/security/held-out tests and compare with baseline.
7. **Integration experiments:** test each subsystem independently, then perform factorial ablations before combining them.
8. **Review:** publish a pull request with tests, provenance, limitations, and rollback instructions.

## First experimental hypotheses

- H1: persistent task/run records improve resumability and audit completeness versus in-memory orchestration.
- H2: candidate lineage plus independent evaluation reduces regressions compared with selecting only the newest generated patch.
- H3: explicit capability grants reduce unintended side effects compared with ambient tool access.
- H4: a separate evaluator catches a measurable fraction of candidate defects missed by the proposing agent.

Each hypothesis must be preregistered with metrics and acceptance criteria before the corresponding experiment.

## Provenance and references

- DGM: https://github.com/kew-lab/darwin-godel-machine
- DGM paper: https://arxiv.org/abs/2505.22954
- Octopus-SI-OS: https://github.com/miuuyy/Octopus-SI-OS
- AI Scientist v3: https://github.com/SakanaAI/AI-Scientist-v3
- Open Recursion: https://github.com/DeepNeuron/open-recursion

**Current implementation status:** this document is the first integration artifact. No upstream repository has been cloned into this repository, no upstream code has been copied, and no benchmark result is claimed. The next implementation step is the baseline inventory and minimal contracts, followed by tests.
