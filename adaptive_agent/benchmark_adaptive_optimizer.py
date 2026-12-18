"""Reproducible benchmark suite for the adaptive optimizer.

Run with ``python benchmark_adaptive_optimizer.py --help``.
Strategy success rates are descriptive: the adaptive portfolio chooses
strategies non-uniformly, so these are not controlled head-to-head results.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import statistics
from typing import Callable, Sequence

from .adaptive_optimizer import (
    AdaptiveOptimizer,
    Constraint,
    Objective,
    OptimizationResult,
    StrategyProfile,
)


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    objective: Objective
    bounds: tuple[tuple[float, float], ...]
    target: tuple[float, ...]
    transfer_context: str = "continuous"
    constraints: tuple[Constraint, ...] = ()
    optimum: float = 0.0
    objective_tolerance: float = 1e-3
    solution_tolerance: float = 0.1


def _rastrigin(point: Sequence[float]) -> float:
    return 10.0 * len(point) + sum(
        value * value - 10.0 * math.cos(2.0 * math.pi * value) for value in point
    )


def benchmark_cases() -> tuple[BenchmarkCase, ...]:
    """Return deterministic cases with known optima and bounded domains."""
    return (
        BenchmarkCase(
            name="sphere",
            objective=lambda x: sum(value * value for value in x),
            bounds=((-5.12, 5.12), (-5.12, 5.12)),
            target=(0.0, 0.0),
            transfer_context="smooth_unimodal",
            objective_tolerance=1e-3,
            solution_tolerance=0.05,
        ),
        BenchmarkCase(
            name="shifted_sphere",
            objective=lambda x: (x[0] - 1.3) ** 2 + (x[1] + 1.7) ** 2,
            bounds=((-5.0, 5.0), (-5.0, 5.0)),
            target=(1.3, -1.7),
            transfer_context="smooth_unimodal",
            solution_tolerance=0.05,
        ),
        BenchmarkCase(
            name="rosenbrock",
            objective=lambda x: (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2,
            bounds=((-2.0, 2.0), (-2.0, 2.0)),
            target=(1.0, 1.0),
            transfer_context="narrow_valley",
            solution_tolerance=0.2,
        ),
        BenchmarkCase(
            name="rastrigin",
            objective=_rastrigin,
            bounds=((-5.12, 5.12), (-5.12, 5.12)),
            target=(0.0, 0.0),
            transfer_context="multimodal",
            objective_tolerance=0.1,
            solution_tolerance=0.2,
        ),
        BenchmarkCase(
            name="constrained_quadratic",
            objective=lambda x: (x[0] - 0.2) ** 2 + (x[1] - 0.8) ** 2,
            bounds=((-2.0, 2.0), (-2.0, 2.0)),
            target=(0.2, 0.8),
            transfer_context="constrained_smooth",
            constraints=(lambda x: 1.0 - x[0] - x[1],),
            solution_tolerance=0.1,
        ),
    )


def _validate_config(
    runs: int, budget: int, seed: int, samples_per_candidate: int
) -> None:
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be a positive integer")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if (
        isinstance(samples_per_candidate, bool)
        or not isinstance(samples_per_candidate, int)
        or samples_per_candidate < 1
    ):
        raise ValueError("samples_per_candidate must be a positive integer")


def _summarize(records: list[dict[str, object]]) -> dict[str, object]:
    runs = len(records)
    return {
        "runs": runs,
        "success_rate": sum(record["success"] for record in records) / runs,
        "feasible_rate": sum(record["feasible"] for record in records) / runs,
        "median_value": statistics.median(record["value"] for record in records),
        "median_distance": statistics.median(
            record["distance"] for record in records
        ),
        "median_evaluations": statistics.median(
            record["evaluations"] for record in records
        ),
    }


def _measure(
    case: BenchmarkCase, result: OptimizationResult
) -> dict[str, object]:
    distance = math.sqrt(
        sum((actual - target) ** 2 for actual, target in zip(result.x, case.target))
    )
    return {
        "value": result.value,
        "distance": distance,
        "evaluations": result.evaluations,
        "feasible": result.feasible,
        "success": (
            result.feasible
            and abs(result.value - case.optimum) <= case.objective_tolerance
            and distance <= case.solution_tolerance
        ),
    }


def run_benchmarks(
    *,
    runs: int = 5,
    budget: int = 1000,
    seed: int = 1,
    samples_per_candidate: int = 1,
    transfer: bool = False,
) -> dict[str, object]:
    """Run all benchmark cases and return JSON-serializable aggregate metrics."""
    _validate_config(runs, budget, seed, samples_per_candidate)
    if not isinstance(transfer, bool):
        raise ValueError("transfer must be a boolean")

    problem_reports = []
    profile = StrategyProfile({})
    for problem_index, case in enumerate(benchmark_cases()):
        results = []
        optimizer_results = []
        strategy_uses: dict[str, int] = {}
        strategy_successes: dict[str, int] = {}
        for run_index in range(runs):
            optimizer = AdaptiveOptimizer(
                seed=seed + problem_index * runs + run_index,
                strategy_profile=profile if transfer else None,
            )
            result = optimizer.minimize(
                case.objective,
                case.bounds,
                max_evaluations=budget,
                constraints=case.constraints,
                samples_per_candidate=samples_per_candidate,
                transfer_context=case.transfer_context,
            )
            optimizer_results.append(result)
            results.append(_measure(case, result))
            for name, count in result.strategy_uses.items():
                strategy_uses[name] = strategy_uses.get(name, 0) + count
            for name, count in result.strategy_successes.items():
                strategy_successes[name] = strategy_successes.get(name, 0) + count

        if transfer:
            for result in optimizer_results:
                profile = profile.updated_with(result, context=case.transfer_context)

        trials = sum(strategy_uses.values())
        problem_reports.append(
            {
                "name": case.name,
                "transfer_context": case.transfer_context,
                **_summarize(results),
                "strategy_trials": strategy_uses,
                "strategy_successes": strategy_successes,
                "strategy_success_rates": {
                    name: strategy_successes[name] / count if count else None
                    for name, count in strategy_uses.items()
                },
                "portfolio_trial_share": {
                    name: count / trials if trials else 0.0
                    for name, count in strategy_uses.items()
                },
            }
        )

    return {
        "configuration": {
            "runs_per_problem": runs,
            "objective_call_budget": budget,
            "samples_per_candidate": samples_per_candidate,
            "base_seed": seed,
            "cross_problem_transfer": transfer,
        },
        "problems": problem_reports,
        "strategy_profile": profile.to_dict() if transfer else None,
    }


def run_transfer_comparison(
    *,
    runs: int = 5,
    budget: int = 1000,
    seed: int = 1,
    samples_per_candidate: int = 1,
) -> dict[str, object]:
    """Compare transfer with cold starts using paired seeds on each problem.

    The profile for a problem is built only from earlier benchmark problems.
    Each transfer run is paired with a cold-start run using the same seed and
    objective-call budget. A negative objective delta or distance delta favors
    transfer; a positive success-rate delta favors transfer.
    """
    _validate_config(runs, budget, seed, samples_per_candidate)
    profile = StrategyProfile({})
    problem_reports = []

    for problem_index, case in enumerate(benchmark_cases()):
        cold_records = []
        transfer_records = []
        transfer_results = []
        paired_runs = []
        for run_index in range(runs):
            run_seed = seed + problem_index * runs + run_index
            cold_result = AdaptiveOptimizer(seed=run_seed).minimize(
                case.objective,
                case.bounds,
                max_evaluations=budget,
                constraints=case.constraints,
                samples_per_candidate=samples_per_candidate,
                transfer_context=case.transfer_context,
            )
            transfer_result = AdaptiveOptimizer(
                seed=run_seed,
                strategy_profile=profile,
            ).minimize(
                case.objective,
                case.bounds,
                max_evaluations=budget,
                constraints=case.constraints,
                samples_per_candidate=samples_per_candidate,
                transfer_context=case.transfer_context,
            )
            cold = _measure(case, cold_result)
            transferred = _measure(case, transfer_result)
            cold_records.append(cold)
            transfer_records.append(transferred)
            transfer_results.append(transfer_result)
            paired_runs.append(
                {
                    "seed": run_seed,
                    "cold_start": cold,
                    "transfer": transferred,
                    "objective_delta": transferred["value"] - cold["value"],
                    "distance_delta": transferred["distance"] - cold["distance"],
                    "success_delta": int(transferred["success"])
                    - int(cold["success"]),
                }
            )

        problem_reports.append(
            {
                "name": case.name,
                "transfer_context": case.transfer_context,
                "cold_start": _summarize(cold_records),
                "transfer": _summarize(transfer_records),
                "paired_median_objective_delta": statistics.median(
                    run["objective_delta"] for run in paired_runs
                ),
                "paired_median_distance_delta": statistics.median(
                    run["distance_delta"] for run in paired_runs
                ),
                "paired_success_rate_delta": statistics.mean(
                    run["success_delta"] for run in paired_runs
                ),
                "paired_runs": paired_runs,
            }
        )
        for result in transfer_results:
            profile = profile.updated_with(result, context=case.transfer_context)

    return {
        "configuration": {
            "runs_per_problem": runs,
            "objective_call_budget": budget,
            "samples_per_candidate": samples_per_candidate,
            "base_seed": seed,
            "comparison": "paired_transfer_vs_cold_start",
        },
        "problems": problem_reports,
        "transfer_training_profile": profile.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5, help="independent seeds per problem")
    parser.add_argument("--budget", type=int, default=1000, help="objective-call budget per run")
    parser.add_argument("--seed", type=int, default=1, help="base random seed")
    parser.add_argument(
        "--samples-per-candidate",
        type=int,
        default=1,
        help="objective replicates per proposed point",
    )
    transfer_modes = parser.add_mutually_exclusive_group()
    transfer_modes.add_argument(
        "--transfer",
        action="store_true",
        help="carry learned strategy priors from completed problems to later ones",
    )
    transfer_modes.add_argument(
        "--compare-transfer",
        action="store_true",
        help="compare transfer against paired cold starts",
    )
    args = parser.parse_args()
    if args.compare_transfer:
        report = run_transfer_comparison(
            runs=args.runs,
            budget=args.budget,
            seed=args.seed,
            samples_per_candidate=args.samples_per_candidate,
        )
    else:
        report = run_benchmarks(
            runs=args.runs,
            budget=args.budget,
            seed=args.seed,
            samples_per_candidate=args.samples_per_candidate,
            transfer=args.transfer,
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
