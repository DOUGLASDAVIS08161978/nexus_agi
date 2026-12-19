"""Iteration 12: multi-regime evaluation and feature-shift monitoring.

All data are synthetic. Candidate selection uses validation targets only.
Holdout targets are used only for final reporting. Feature-shift detection
uses input features only and cannot detect every form of concept drift.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Sample:
    x: float
    y: float


def _mse(samples: Iterable[Sample], correction: float) -> float:
    items = list(samples)
    if not items:
        raise ValueError("evaluation samples must not be empty")
    return sum((s.y - (s.x + correction)) ** 2 for s in items) / len(items)


def _make_regime(seed: int, count: int, bias: float, noise: float,
                 x_start: float = 0.0, x_step: float = 1.0) -> list[Sample]:
    rng = random.Random(seed)
    return [
        Sample(x_start + i * x_step, x_start + i * x_step + bias
               + rng.gauss(0.0, noise))
        for i in range(count)
    ]


class FeatureShiftMonitor:
    """Input-only standardized mean-shift alarm; not a concept-drift detector."""

    def __init__(self, reference: Iterable[float], threshold: float = 2.0):
        values = [float(x) for x in reference]
        if len(values) < 2:
            raise ValueError("reference requires at least two values")
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self.mean = statistics.mean(values)
        self.stdev = statistics.stdev(values) or 1e-12
        self.threshold = float(threshold)

    def inspect(self, incoming: Iterable[float]) -> dict:
        values = [float(x) for x in incoming]
        if len(values) < 2:
            raise ValueError("incoming requires at least two values")
        z = abs(statistics.mean(values) - self.mean) / self.stdev
        return {
            "standardized_mean_distance": z,
            "threshold": self.threshold,
            "feature_shift_detected": z >= self.threshold,
            "scope": "input feature mean only; cannot detect label/concept drift",
        }


def _bootstrap_gain_interval(deltas: list[float], seed: int = 41,
                             draws: int = 1000) -> dict:
    """Percentile interval for paired per-sample squared-error gain."""
    if not deltas:
        raise ValueError("deltas must not be empty")
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        means.append(statistics.mean(sample))
    means.sort()
    return {
        "mean_gain": statistics.mean(deltas),
        "percentile_95_interval": [
            means[int(0.025 * (draws - 1))],
            means[int(0.975 * (draws - 1))],
        ],
        "method": "paired bootstrap percentile interval; synthetic data only",
        "draws": draws,
    }


def run_iteration12(seed: int = 20261219) -> dict:
    """Run deterministic multi-regime evaluation with validation-only selection."""
    train = _make_regime(seed, 40, bias=2.0, noise=0.15)
    validation = _make_regime(seed + 1, 20, bias=2.0, noise=0.15,
                              x_start=50.0)
    iid_holdout = _make_regime(seed + 2, 30, bias=2.0, noise=0.15,
                               x_start=80.0)
    mild_shift = _make_regime(seed + 3, 30, bias=1.0, noise=0.15,
                              x_start=110.0)
    severe_shift = _make_regime(seed + 4, 30, bias=-1.0, noise=0.15,
                                x_start=140.0)

    candidates = [i / 4 for i in range(-8, 17)]
    selected = min(candidates, key=lambda c: (_mse(validation, c), abs(c)))
    baseline = 0.0

    reference_x = [s.x for s in train]
    feature_monitor = FeatureShiftMonitor(reference_x, threshold=2.0)
    shift_checks = {
        "iid": feature_monitor.inspect([s.x for s in iid_holdout]),
        "mild_shift": feature_monitor.inspect([s.x for s in mild_shift]),
        "severe_shift": feature_monitor.inspect([s.x for s in severe_shift]),
    }

    def paired_deltas(samples: list[Sample]) -> list[float]:
        return [
            (s.y - (s.x + baseline)) ** 2
            - (s.y - (s.x + selected)) ** 2
            for s in samples
        ]

    regime_metrics = {}
    for name, samples in (
        ("iid", iid_holdout),
        ("mild_target_shift", mild_shift),
        ("severe_target_shift", severe_shift),
    ):
        regime_metrics[name] = {
            "baseline_mse": _mse(samples, baseline),
            "candidate_mse": _mse(samples, selected),
            "candidate_gain": _mse(samples, baseline) - _mse(samples, selected),
        }

    report = {
        "experiment": "omega_iteration12_multiregime",
        "seed": seed,
        "sample_counts": {
            "train": len(train), "validation": len(validation),
            "iid_holdout": len(iid_holdout), "mild_shift": len(mild_shift),
            "severe_shift": len(severe_shift),
        },
        "candidate_count": len(candidates),
        "selected_correction": selected,
        "selection_data": "validation_only",
        "holdout_used_for_selection": False,
        "validation": {
            "baseline_mse": _mse(validation, baseline),
            "candidate_mse": _mse(validation, selected),
        },
        "regimes": regime_metrics,
        "paired_iid_gain_interval": _bootstrap_gain_interval(
            paired_deltas(iid_holdout), seed=seed + 5
        ),
        "feature_shift_checks": shift_checks,
        "deployment_recommendation": (
            "retain_baseline_pending_review"
            if shift_checks["iid"]["feature_shift_detected"]
            else "candidate_eligible_for_human_review_only"
        ),
        "limitations": [
            "synthetic one-dimensional regression task",
            "input-only mean shift does not detect all concept drift",
            "bootstrap interval is illustrative, not a real-world guarantee",
            "candidate is not automatically deployed",
            "no claim of AGI, consciousness, or subjective experience",
        ],
    }
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"),
                           allow_nan=False)
    report["report_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return report
