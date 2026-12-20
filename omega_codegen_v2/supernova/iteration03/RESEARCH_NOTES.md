# SUPERNOVA Iteration 3 — Research Notes

Research was performed through connected GitHub and Hugging Face repositories on 2026-12-19. The references below informed architecture and benchmark choices; no upstream source code was copied into this iteration.

## Repository findings

### Darwin Gödel Machine
- Repository inspected: https://github.com/jennyzzt/dgm
- README describes iterative self-modification validated empirically on coding benchmarks.
- README links an Apache-2.0 license and the paper https://arxiv.org/abs/2505.22954.
- The README setup explicitly calls for Docker because it executes model-generated code. This is a material security requirement, not an optional convenience.
- We use the *research pattern* of candidate generation plus empirical evaluation, not its implementation. License file and pinned commit must be reviewed before copying code.

### SWE-agent and mini-SWE-agent
- Inspected https://github.com/SWE-agent/SWE-agent and https://github.com/SWE-agent/mini-SWE-agent.
- SWE-agent's current README says development focus has moved to mini-SWE-agent, which it recommends as the simpler successor.
- mini-SWE-agent documents local, container and other isolated environment support, and model-provider compatibility. It is a candidate execution adapter, not yet integrated.
- Do not infer current benchmark superiority from promotional README claims; run matched tasks under a common harness.

## Hugging Face model metadata

### Qwen3-Coder-30B-A3B-Instruct
- https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- Hub metadata at inspection: Apache-2.0, ungated; revision SHA b2cff646eb4bb1d68355c01b18ae02e7cf42d120.
- Hub reported a live Amazon Bedrock provider. This does not mean this project has credentials or has invoked the model.
- Candidate for later controlled model comparison. Pin revision and verify runtime/licensing before use.

## Benchmark dataset structures

### SWE-bench Verified
- https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified
- Viewer structure: one default/test split, 500 rows, 17 columns.
- Relevant fields include repo, base_commit, instance_id, problem_statement, patch, test_patch, eval_script, FAIL_TO_PASS and PASS_TO_PASS.
- Use as a held-out benchmark only under the benchmark's terms and evaluation protocol. Do not train on or tune prompts against the test split.

### SWE-bench Pro
- https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro
- Viewer structure returned default/test 642 rows (19 columns), hard/test 51 rows (19 columns), and v1/test 731 rows (16 columns).
- Default schema includes repo, base_commit, instance_id, problem_statement, requirements, interface, repo_language, fail_to_pass, pass_to_pass and Docker image metadata.
- Its separate hard config is useful for reporting robustness; do not merge splits or compare scores without stating the exact config/revision.

## Hugging Face Space review

- Inspected https://huggingface.co/spaces/bstraehle/multi-agent-ai-microsoft-coding. Its advertised MCP tool requires both Anthropic and OpenAI API keys; neither key was supplied, so no second-model review was run.
- Inspected https://huggingface.co/spaces/SWE-Arena/SWE-Agent-Arena. It is running on CPU-basic but exposes no MCP tools through the connected interface.
- Connected Hugging Face identity is CHATGPT369, not the user's GitHub identity. No Space or repository was created under that identity.

## Integration decisions
1. Keep the evolutionary archive independent of any specific coding-agent framework.
2. Record model ID/revision, prompt digest, repository commit, benchmark config/split, tool budget, environment image digest, evaluator version and patch digest for every future run.
3. Require independent tests, holdout freshness, provenance checks and security checks before archive admission.
4. Preserve the evaluator and promotion policy outside the optimizer.
5. Never execute model-generated patches without disposable isolation, no secrets, resource limits and default-deny network policy.
6. No state-of-the-art or AGI claim is made by this prototype.
