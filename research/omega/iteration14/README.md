# OMEGA Iteration 14 — Recursive Improvement Laboratory

## Additions
- Immutable, content-addressed candidate configurations.
- Bounded parameter proposal search using validation data only.
- Disjoint rolling verification windows.
- Paired bootstrap 95% confidence interval; the lower bound must exceed zero.
- Minimum relative improvement threshold.
- Stress-suite regression guard.
- Finite-output, bounded-prediction, and parameter-range invariants.
- Append-only JSONL experiment/promotion ledger.
- Explicit rollback to the previous immutable candidate.

## Run
```bash
python -m pip install numpy
python -m unittest -v test_iteration_14.py
python omega_iteration_14.py
```

## Safety and scientific scope
The laboratory evolves bounded numeric policy parameters, not its own source code or model weights. It does not autonomously alter permissions, tools, or safety constraints. The benchmark is a synthetic additive-context prediction task, not an AGI test. A passing result only supports this narrow experiment. Rolling holdouts and bootstrap intervals reduce some overfitting risks but do not guarantee performance under arbitrary distribution shift. Human review remains required before any real system change.
