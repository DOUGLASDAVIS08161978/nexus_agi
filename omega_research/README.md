# OMEGA Research Integration — Iteration 11

This package adds a reproducible, bounded research simulator to the existing Nexus AGI repository. It reuses the repository's existing adaptive/metacognitive controller and ARIA integration through an explicit adapter; it does not replace those systems.

## Run

From the repository root:

```bash
python -m unittest -v omega_research.test_research_vm
python - <<'PY'
import json
from omega_research import run_experiment
print(json.dumps(run_experiment("omega_research.sqlite3"), indent=2))
PY
```

To connect to already-created Nexus services:

```python
from omega_research import NexusOmegaBridge
bridge = NexusOmegaBridge(controller=existing_controller,
                          aria_system=existing_aria_system,
                          journal_path="omega_research.sqlite3")
report = bridge.run_research_cycle()
```

## Design

- Validation-only candidate selection; holdout metrics are reporting-only.
- Separate IID and shifted holdout diagnostics; shift alarm blocks automatic adoption.
- SQLite experiment journal with SHA-256 integrity checks.
- Toy global workspace and bounded strange-loop monitor.
- Explicit two-bit causal transition table; this is intervention sensitivity, **not** formal IIT Phi.
- Existing ARIA event journal is used when available. Existing human approval gates remain authoritative.
- No generated-code execution, shell tool, remote hardware, or automatic production deployment.

All results are synthetic research diagnostics, not evidence of AGI or subjective experience.
