# OMEGA Codegen v2

A standard-library-first coding-agent subsystem for Nexus AGI. It generates candidate diffs, validates path scope, evaluates patches in disposable Git worktrees inside Docker, records optional independent LLM review, and learns bounded prompt strategies.

## Safety boundaries
- Generated code is never executed on the host. Docker images must use a full `@sha256:` digest.
- Containers have no network, read-only root/source mounts, dropped capabilities, no-new-privileges, PID/memory/CPU limits, and temporary storage. No host secrets are forwarded.
- Two distinct test commands are mandatory. Both must pass. Distinct commands do not guarantee independent coverage; configure a genuinely separate verifier suite.
- Binary, symlink, rename, traversal, `.git`, oversized, and out-of-scope patches are rejected.
- A second-model reviewer is advisory only. It cannot approve. The system returns candidates for human review; it never edits the original checkout, pushes, merges, or self-promotes.
- Memory is hash-chained JSONL with a separate atomic head checkpoint. Tail deletion/corruption fails closed. This is tamper-evident, not proof against an attacker rewriting both files.
- Strategy learning selects from a fixed UCB1 pool and cannot alter tests, sandbox, evaluator, or promotion policy.

## Termux / Linux
```bash
pkg install python git -y
python -m unittest discover -s omega_codegen_v2/tests -v
python main.py --system codegen doctor --repo .
python main.py --system codegen memory-verify --memory .omega/codegen.jsonl
```
Termux supports offline unit tests. Real execution requires a Docker-compatible Linux host or VM.

Set `OMEGA_LLM_ENDPOINT`, `OMEGA_LLM_MODEL`, `OMEGA_LLM_API_KEY`; optionally set `OMEGA_REVIEW_ENDPOINT`, `OMEGA_REVIEW_MODEL`, and `OMEGA_REVIEW_API_KEY`. Never commit keys. Use JSON argv arrays for test commands, e.g. `["python","-m","pytest","-q"]`, and a separate independent verifier command.

## Research references
- [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) (MIT): concise agent loop and bounded execution; OMEGA code is independently written.
- [SWE-bench](https://github.com/SWE-bench/SWE-bench) (MIT): repository issue-resolution benchmark.
- [UTBoost](https://github.com/CUHK-Shenzhen-SE/UTBoost): independent/augmented tests.
- [SWE-CI](https://github.com/SKYLENAGE-AI/SWE-CI): long-horizon maintainability.
