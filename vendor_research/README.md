# Nexus OMEGA vendor research adapters

A standard-library-only, clean-room package that adapts selected ideas from Google ADK/LangExtract, Microsoft Agent Framework/GraphRAG, and Meta FAISS/PurpleLlama into small testable Nexus components.

## Components

- BoundedWorkflow: deterministic DAG execution, dependency checks, cycle rejection, bounded step count, and explicit approval gates.
- EvidenceLedger: append-only in-memory evidence records with source metadata and SHA-256 receipts.
- GraphEvidenceIndex: bounded lexical-seed graph traversal for evidence discovery.
- DenseVectorIndex: exact cosine-similarity baseline for small experiments; replace with FAISS when scale justifies an optional dependency.
- NexusResearchBridge: event-writer injection point for ARIA journaling. It never accesses private Nexus fields or silently bypasses approval.

## Tests

Run: python -m unittest -v vendor_research.test_adapters

See SOURCES.md for upstream links, observed licenses, and reuse boundaries.


## Iteration 14 — bounded recursive evolution

- `CandidateArchive` records bounded candidate lineage and validates parent references.
- `Evaluation` binds per-task scores to a benchmark SHA-256 digest.
- `compare_paired` requires identical task IDs and benchmark identity, then blocks protected-task regressions.
- `approve_promotion` keeps eligibility separate from explicit human authorization.
- Candidate proposals are inert metadata; no source mutation, shell, generated-code execution, or automatic deployment is provided.

Run: `python -m unittest -v vendor_research.test_adapters vendor_research.test_recursive_evolution`.

See [RESEARCH_INTAKE_ITERATION14.md](RESEARCH_INTAKE_ITERATION14.md) for the source survey, licensing notes and model-weight decision.


## Iteration 15 — contextual memory and architecture feedback

- `DependencyGraph` reports SCC/cycle counts, depth, fan-in/out, isolated nodes and edge density using bounded iterative graph analysis.
- `ArchitectureBaseline` detects structural regressions against a captured snapshot.
- `ContextualMemoryIndex` provides partition-scoped retrieval for repeated entities and changing facts.
- `evaluate_memory` reports synthetic Recall@k and MRR; fixtures are not CAME-Bench data.
- `frame_untrusted_memory` labels retrieved content as reference data; it is not a security boundary.

Run: `python -m unittest -v vendor_research.test_adapters vendor_research.test_recursive_evolution vendor_research.test_iteration15`.

See [RESEARCH_INTAKE_ITERATION15.md](RESEARCH_INTAKE_ITERATION15.md) for GitLab/Hugging Face findings, license review and reuse decisions.
