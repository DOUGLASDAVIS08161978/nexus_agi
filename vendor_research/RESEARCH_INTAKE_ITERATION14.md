# External AI/AGI research intake — Iteration 14

Date: 2026-12-19  
Target: Nexus AGI / OMEGA research package  
Scope: targeted public-source reconnaissance, not an exhaustive scan of every repository.

## Selected sources and decisions

| Source | What was inspected | License / access | Reuse decision |
|---|---|---|---|
| [rsi-gear/gear](https://github.com/rsi-gear/gear) | README, package manifest, LICENSE; two-level task/outer optimization loops, harness versioning, candidate ranking, budgets, archives and evaluation tooling | MIT; source inspected via connected GitHub repository access | Clean-room Python adapter in `recursive_evolution.py`; no upstream files copied. The full Gear runtime is TypeScript/Python with additional dependencies and is not vendored here. |
| [Darwin Gödel Machine paper](https://arxiv.org/abs/2505.22954) and [Sakana research overview](https://sakana.ai/dgm/) | Open-ended archive of agent variants and empirical benchmark selection | Research/paper review; no source import | Adopted the research pattern of retaining diverse candidate lineages and evaluating changes. No unrestricted self-modification. |
| [Qwen-AgentWorld-35B-A3B](https://huggingface.co/Qwen/Qwen-AgentWorld-35B-A3B) | Hugging Face model card, license, architecture summary and benchmark description | Apache-2.0 model card; 35B total / 3B active parameters; weights comprise 21 large shards | Record as a future optional environment-simulation model. No weights copied: model is roughly 69 GB and requires substantial inference resources; validate model code/config and benchmark claims before deployment. |
| [Agentic AI Security Demos](https://gitlab.com/radanliev/agentic-security-demos) | GitLab README and LICENSE; offline synthetic exercises for prompt injection, tool authority, supply chain, memory, provenance and evaluation | MIT; README explicitly says demos are teaching fixtures, not publications | Use as a security-test inspiration and review checklist. No demo code copied in this iteration. |
| GitLab search for `superintelligence` | Project titles and metadata | Search results included several title-heavy slide/blueprint repositories and an older crypto-oriented project; no convincing maintained AGI implementation was established | No code imported. Search by title alone is not evidence of technical merit. |

## Iteration 14 implementation

- `CandidateArchive`: bounded candidate lineage with known-parent checks and a stable SHA-256 digest.
- `Evaluation`: score records tied to a benchmark digest and explicit task IDs.
- `compare_paired`: requires identical benchmark and task sets; checks minimum mean gain and protected-task regressions.
- `approve_promotion`: separates eligibility from human authorization. No candidate is promoted by evaluation alone.
- Candidate proposals are inert metadata. The package does not edit files, execute generated code, invoke shells, or import candidate code.

## Known limitations

- This is a clean-room research adapter, not a port of the full GEAR or DGM codebase.
- The evaluator and score provenance remain caller responsibilities; production use needs signed run manifests and isolated evaluation workers.
- A passing toy test suite does not establish agent capability, AGI, ASI, consciousness, or subjective experience.
- The Hugging Face model is not included; model license, model card, tokenizer/config, runtime compatibility, benchmark methodology and hardware cost require a separate review.
- GitLab search results are relevance-ranked and incomplete; this survey does not establish that no other useful GitLab repositories exist.
