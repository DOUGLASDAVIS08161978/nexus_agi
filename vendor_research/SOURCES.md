# External research sources and reuse policy

This package contains clean-room implementations of general design patterns. It does not copy source files, vendor dependencies, model weights, or proprietary assets from the projects below. Repository licenses apply to their respective upstream material; no license is treated as permission to relicense third-party code. Recheck each repository's component-level terms before any future code or model-weight import.

| Organization | Repository | Ideas reviewed | Observed license | Decision |
|---|---|---|---|---|
| Google | https://github.com/google/adk-python | Typed agent workflows, graph execution, routing, retries, state, human confirmation, evaluation | Apache-2.0 | Independently implemented bounded DAG and approval gate; no ADK import. |
| Google | https://github.com/google/langextract | Structured extraction with source-grounded evidence and provenance | Apache-2.0 | Added source/excerpt/confidence evidence records and content hashes; no LLM extraction dependency. |
| Microsoft | https://github.com/microsoft/agent-framework | Sequential, concurrent, handoff and group orchestration | MIT | Used workflow patterns as design input; no framework runtime copied. |
| Microsoft | https://github.com/microsoft/graphrag | Graph-based retrieval and knowledge-graph context | MIT; upstream README says largely maintenance mode | Added a bounded graph evidence retriever, not a full GraphRAG pipeline. |
| Meta / Facebook Research | https://github.com/facebookresearch/faiss | Dense-vector similarity, cosine/dot-product retrieval, index tuning | MIT | Added exact cosine baseline; optional FAISS adapter is a future scale step. |
| Meta | https://github.com/meta-llama/llama | Llama inference reference | Llama 2 Community License in this deprecated repository; newer releases have their own terms | No weights or inference code imported. |
| Meta | https://github.com/meta-llama/PurpleLlama | LLM safety evaluation and input/output safeguards | Component-specific: MIT for evals/benchmarks; Llama Community terms for models | No PurpleLlama code/model assets imported; separate safety-eval integration needs component review. |

## Survey limits

This is a targeted survey of selected high-relevance public repositories, not an exhaustive audit of every repository owned by Google, Microsoft, or Meta. These organizations maintain thousands of repositories. Top-level README and license metadata were reviewed for the selected repositories; individual directories, bundled datasets, model weights, and transitive dependencies can carry different terms.

The adapters are original standard-library Python. The vector index is an educational exact-search baseline, not FAISS performance. The graph retriever is lexical-seeded traversal, not full GraphRAG. The workflow runner is not ADK or Microsoft Agent Framework. No model weights are included. Model licenses, acceptable-use terms, access restrictions, and hardware requirements must be checked before any model integration.

| GEAR | https://github.com/rsi-gear/gear | Two-level harness optimization, benchmark feedback, candidate ranking, bounded budgets and retained variants | MIT | Added clean-room paired-evaluation and candidate-archive primitives; no upstream files copied. |
| Hugging Face / Qwen | https://huggingface.co/Qwen/Qwen-AgentWorld-35B-A3B | Language world-model approach for environment-state prediction across agent interaction domains | Apache-2.0 model card; weights are large and separate | Recorded as an optional future simulator. No model weights or remote code copied. |
| GitLab | https://gitlab.com/radanliev/agentic-security-demos | Offline synthetic security exercises for tool authority, prompt injection, memory, provenance and evaluation | MIT | Used as test-design inspiration only; no demo code copied. |


| GitLab | https://gitlab.com/ncz-os/mnemos | Apache-2.0 | Persistent memory, bounded retrieval-weight rules, provenance and prompt-injection defenses | Clean-room context-scoped memory and untrusted-data framing; no upstream source copied. |
| GitHub | https://github.com/sentrux/sentrux | MIT | Architecture graph metrics, baseline snapshots and structural regression gates | Clean-room dependency-graph analyzer and baseline comparator; no upstream Rust source copied. |
| Hugging Face | https://huggingface.co/datasets/Seattleyrz/CAME-Bench | MIT dataset | Partitioned long-horizon memory benchmark schema and evaluation task families | Original synthetic context-interference fixtures only; no dataset rows or benchmark code copied. |
| Hugging Face | https://huggingface.co/datasets/leeroy-jankins/OWASP-Agentic-AI-Threats | CC-BY-SA-4.0 | Agentic threat categories | Used as a research checklist only; no dataset contents copied. |
| Hugging Face | https://huggingface.co/sai-org/dream-rsi-circle-packing | Apache-2.0 tag | Recursive self-improvement exploration artifact | Catalogued for later review; no code or weights copied. |

