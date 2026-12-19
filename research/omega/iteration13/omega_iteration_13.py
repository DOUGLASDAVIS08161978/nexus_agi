"""OMEGA Iteration 13: uncertainty-aware context inference.

A reproducible synthetic benchmark for context-conditioned bias correction.
This is a toy statistical experiment, not an AGI or consciousness test.
Requires Python 3.10+ and NumPy.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

K = 4
BASE_BIASES = np.array([-2.5, -0.8, 1.2, 3.0], dtype=float)
RATES = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65)


def dataset(seed: int, n: int, biases: np.ndarray, cue_noise: float):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 2.5, n)
    context = rng.integers(0, K, n)
    y = x + biases[context] + rng.normal(0.0, 1.0, n)
    cue = context.copy()
    corrupt = rng.random(n) < cue_noise
    for idx in np.flatnonzero(corrupt):
        cue[idx] = rng.choice([c for c in range(K) if c != context[idx]])
    return x, context, cue, y


def corrupt_cue(seed: int, true_context: np.ndarray, rate: float):
    rng = np.random.default_rng(seed)
    cue = true_context.copy()
    is_corrupt = rng.random(len(cue)) < rate
    for idx in np.flatnonzero(is_corrupt):
        cue[idx] = rng.choice([c for c in range(K) if c != true_context[idx]])
    # Separate noisy quality telemetry: high on clean cues, low on corrupted cues.
    quality = np.where(is_corrupt, rng.beta(2, 8, len(cue)), rng.beta(8, 2, len(cue)))
    return cue, quality


def fit(train_x, train_context, train_cue, train_y, shrinkage=8.0):
    residual = train_y - train_x
    global_bias = float(residual.mean())
    counts = np.bincount(train_context, minlength=K).astype(float)
    sums = np.bincount(train_context, weights=residual, minlength=K)
    raw = np.divide(sums, counts, out=np.full(K, global_bias), where=counts > 0)
    local = counts / (counts + shrinkage) * raw + shrinkage / (counts + shrinkage) * global_bias
    confusion = np.ones((K, K), dtype=float)
    for truth, observed in zip(train_context, train_cue):
        confusion[observed, truth] += 1.0
    posterior = confusion / confusion.sum(axis=1, keepdims=True)
    return global_bias, local, posterior


def adaptive_predict(x, cue, quality, global_bias, local_bias, posterior, strength, power):
    p = posterior[cue]
    contextual = p @ local_bias
    confidence = np.clip(quality, 0.0, 1.0) ** power
    correction = global_bias + strength * confidence * (contextual - global_bias)
    return x + correction


def mse(pred, target):
    return float(np.mean((pred - target) ** 2))


def run(runs=50):
    results = {str(r): {"global": [], "hard_context": [], "adaptive": []} for r in RATES}
    oracle_scores, selected_params = [], []
    for run_id in range(runs):
        rng = np.random.default_rng(20261219 + run_id)
        biases = BASE_BIASES + rng.normal(0, 0.10, K)
        tr_x, tr_c, _, tr_y = dataset(100000 + run_id, 800, biases, 0.10)
        va_x, va_c, _, va_y = dataset(200000 + run_id, 400, biases, 0.10)
        te_x, te_c, _, te_y = dataset(300000 + run_id, 800, biases, 0.0)
        tr_q, _ = corrupt_cue(110000 + run_id, tr_c, 0.10)
        va_q, va_quality = corrupt_cue(210000 + run_id, va_c, 0.10)
        gb, local, posterior = fit(tr_x, tr_c, tr_q, tr_y)

        global_scales = np.linspace(0.0, 1.5, 61)
        global_scale = min(global_scales, key=lambda s: mse(va_x + s * gb, va_y))
        best = None
        for strength in (0.5, 0.75, 1.0, 1.25):
            for power in (0.5, 1.0, 2.0):
                score = mse(adaptive_predict(va_x, va_q, va_quality, gb, local, posterior, strength, power), va_y)
                if best is None or score < best[0]:
                    best = (score, strength, power)
        _, strength, power = best
        selected_params.append([strength, power])

        oracle_scores.append(mse(te_x + local[te_c], te_y))
        for rate in RATES:
            cue, quality = corrupt_cue(400000 + run_id * 100 + int(rate * 1000), te_c, rate)
            results[str(rate)]["global"].append(mse(te_x + global_scale * gb, te_y))
            results[str(rate)]["hard_context"].append(mse(te_x + local[cue], te_y))
            results[str(rate)]["adaptive"].append(mse(adaptive_predict(te_x, cue, quality, gb, local, posterior, strength, power), te_y))

    means = {rate: {name: float(np.mean(scores)) for name, scores in group.items()} for rate, group in results.items()}
    wins = {rate: int(np.sum(np.asarray(results[rate]["adaptive"]) < np.asarray(results[rate]["global"]))) for rate in results}
    return {
        "experiment": "OMEGA Iteration 13 — uncertainty-aware context inference",
        "seed": 20261219,
        "runs": runs,
        "examples_per_run": {"train": 800, "validation": 400, "test": 800},
        "training_cue_corruption": 0.10,
        "test_cue_corruption_rates": list(RATES),
        "mean_test_mse": means,
        "adaptive_wins_vs_global": wins,
        "oracle_context_mean_test_mse": float(np.mean(oracle_scores)),
        "mean_selected_adaptive_parameters": np.mean(selected_params, axis=0).tolist(),
        "method": "Posterior over context plus a separate noisy cue-quality telemetry channel; quality-gated interpolation between global and contextual residual estimates.",
        "limitations": [
            "Synthetic four-context additive-bias task only; not a language or reasoning benchmark.",
            "Context labels are predefined and supplied during training; semantic context discovery is not tested.",
            "Oracle-context score is an upper-bound diagnostic, not a fair deployable baseline.",
            "Validation conditions use 10% cue corruption; test stress conditions vary independently.",
            "Adaptive reliability depends on an explicit independent quality telemetry signal; real systems must validate that signal and cannot assume it exists for free.",
            "No claim of AGI, consciousness, or formal Integrated Information Theory computation."
        ]
    }


if __name__ == "__main__":
    result = run()
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
