"""Adaptive portfolio optimizer for bounded continuous black-box objectives.

The optimizer learns which proposal strategies are useful *during a run*.
It does not synthesize or execute code. The objective must be deterministic
or tolerate noisy evaluations; variables are treated as continuous values.
Inequality constraints use the convention ``g(x) <= 0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import random
import statistics
from typing import Callable, Sequence


Objective = Callable[[Sequence[float]], float]
Constraint = Callable[[Sequence[float]], float]
_STRATEGY_NAMES = ("gaussian", "differential", "coordinate", "restart")


@dataclass(frozen=True)
class OptimizationResult:
    """Best point found and a compact record of the optimizer's behavior."""

    x: tuple[float, ...]
    value: float
    evaluations: int
    strategy_uses: dict[str, int]
    strategy_successes: dict[str, int]
    feasible: bool
    constraint_violation: float
    objective_samples: int
    objective_std_error: float
    strategy_reward_means: dict[str, float]
    strategy_scales: dict[str, float]


@dataclass(frozen=True)
class StrategyPrior:
    """Portable, non-executable evidence about one proposal strategy."""

    mean_reward: float
    observations: int
    scale: float


@dataclass(frozen=True)
class StrategyProfile:
    """Validated global and task-family transfer priors, serializable as JSON."""

    entries: dict[str, StrategyPrior]
    contexts: dict[str, dict[str, StrategyPrior]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._validate_entries(self.entries)
        if not isinstance(self.contexts, dict):
            raise ValueError("strategy profile contexts must be a mapping")
        for context, entries in self.contexts.items():
            if not isinstance(context, str) or not context:
                raise ValueError("profile context names must be non-empty strings")
            self._validate_entries(entries)

    @staticmethod
    def _validate_entries(entries: dict[str, StrategyPrior]) -> None:
        if not isinstance(entries, dict):
            raise ValueError("strategy profile entries must be a mapping")
        for name, prior in entries.items():
            if name not in _STRATEGY_NAMES or not isinstance(prior, StrategyPrior):
                raise ValueError(f"unsupported strategy profile entry: {name}")
            if (
                not math.isfinite(prior.mean_reward)
                or not 0.0 <= prior.mean_reward <= 1.0
                or isinstance(prior.observations, bool)
                or not isinstance(prior.observations, int)
                or prior.observations < 1
                or not math.isfinite(prior.scale)
                or not 0.015 <= prior.scale <= 0.8
            ):
                raise ValueError(f"invalid prior values for strategy: {name}")

    def for_context(self, context: str | None) -> dict[str, StrategyPrior]:
        """Prefer matching task-family evidence; otherwise use global evidence."""
        if context is not None and context in self.contexts:
            return self.contexts[context]
        return self.entries

    @classmethod
    def from_results(cls, results: Sequence[OptimizationResult]) -> StrategyProfile:
        """Aggregate measured strategy outcomes from completed optimizer runs."""
        reward_sums: dict[str, float] = {}
        scale_sums: dict[str, float] = {}
        observations: dict[str, int] = {}
        for result in results:
            for name, count in result.strategy_uses.items():
                if count <= 0:
                    continue
                reward_sums[name] = (
                    reward_sums.get(name, 0.0)
                    + result.strategy_reward_means[name] * count
                )
                scale_sums[name] = (
                    scale_sums.get(name, 0.0) + result.strategy_scales[name] * count
                )
                observations[name] = observations.get(name, 0) + count
        return cls(
            {
                name: StrategyPrior(
                    mean_reward=min(1.0, max(0.0, reward_sums[name] / count)),
                    observations=count,
                    scale=min(0.8, max(0.015, scale_sums[name] / count)),
                )
                for name, count in observations.items()
            }
        )

    def updated_with(
        self, result: OptimizationResult, *, context: str | None = None
    ) -> StrategyProfile:
        """Merge measured results globally and under an optional task-family key."""
        if context is not None and (not isinstance(context, str) or not context):
            raise ValueError("context must be a non-empty string or None")

        def merge(entries: dict[str, StrategyPrior]) -> dict[str, StrategyPrior]:
            totals = {
                name: (
                    prior.mean_reward * prior.observations,
                    prior.scale * prior.observations,
                    prior.observations,
                )
                for name, prior in entries.items()
            }
            for name, count in result.strategy_uses.items():
                if count <= 0:
                    continue
                old_reward, old_scale, old_count = totals.get(name, (0.0, 0.0, 0))
                totals[name] = (
                    old_reward + result.strategy_reward_means[name] * count,
                    old_scale + result.strategy_scales[name] * count,
                    old_count + count,
                )
            return {
                name: StrategyPrior(
                    min(1.0, max(0.0, reward / count)),
                    count,
                    min(0.8, max(0.015, scale / count)),
                )
                for name, (reward, scale, count) in totals.items()
            }

        contexts = dict(self.contexts)
        if context is not None:
            contexts[context] = merge(contexts.get(context, {}))
        return StrategyProfile(merge(self.entries), contexts)

    def to_dict(self) -> dict[str, object]:
        return {
            "version": 2,
            "strategies": {
                name: {
                    "mean_reward": prior.mean_reward,
                    "observations": prior.observations,
                    "scale": prior.scale,
                }
                for name, prior in sorted(self.entries.items())
            },
            "contexts": {
                context: {
                    name: {
                        "mean_reward": prior.mean_reward,
                        "observations": prior.observations,
                        "scale": prior.scale,
                    }
                    for name, prior in sorted(entries.items())
                }
                for context, entries in sorted(self.contexts.items())
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, serialized: str) -> StrategyProfile:
        try:
            payload = json.loads(serialized)
        except json.JSONDecodeError as error:
            raise ValueError("invalid strategy profile JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("unsupported strategy profile format")
        version = payload.get("version")
        expected_keys = {"version", "strategies"}
        if version == 2:
            expected_keys.add("contexts")
        if (
            isinstance(version, bool)
            or version not in (1, 2)
            or set(payload) != expected_keys
            or not isinstance(payload["strategies"], dict)
        ):
            raise ValueError("unsupported strategy profile format")

        def parse_entries(raw: object) -> dict[str, StrategyPrior]:
            if not isinstance(raw, dict):
                raise ValueError("strategy profile entries must be a mapping")
            parsed: dict[str, StrategyPrior] = {}
            for name, values in raw.items():
                if (
                    not isinstance(values, dict)
                    or set(values) != {"mean_reward", "observations", "scale"}
                ):
                    raise ValueError(f"invalid profile entry for strategy: {name}")
                try:
                    parsed[name] = StrategyPrior(
                        mean_reward=float(values["mean_reward"]),
                        observations=values["observations"],
                        scale=float(values["scale"]),
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"invalid profile entry for strategy: {name}"
                    ) from error
            return parsed

        entries = parse_entries(payload["strategies"])
        contexts = {}
        if version == 2:
            raw_contexts = payload["contexts"]
            if not isinstance(raw_contexts, dict):
                raise ValueError("strategy profile contexts must be a mapping")
            contexts = {
                context: parse_entries(raw_entries)
                for context, raw_entries in raw_contexts.items()
            }
        return cls(entries, contexts)


@dataclass
class _Strategy:
    name: str
    trials: int = 0
    successes: int = 0
    reward_sum: float = 0.0
    scale: float = 0.18
    prior_mean_reward: float = 0.0
    prior_weight: float = 0.0

    @property
    def mean_reward(self) -> float:
        total_weight = self.prior_weight + self.trials
        if total_weight == 0:
            return 0.0
        return (
            self.prior_mean_reward * self.prior_weight + self.reward_sum
        ) / total_weight

    def update(self, reward: float) -> None:
        self.trials += 1
        self.reward_sum += reward
        if reward > 0.0:
            self.successes += 1
            self.scale = min(0.8, self.scale * 1.08)
        else:
            self.scale = max(0.015, self.scale * 0.985)


class AdaptiveOptimizer:
    """Minimize an objective over box bounds, optionally subject to constraints.

    A UCB-style bandit allocates evaluations among Gaussian mutation,
    differential mutation, coordinate search, and global/local restart.
    Strategy rewards are based on improvement of the incumbent, and each
    strategy adapts its own step scale as it succeeds or stalls. Inequality
    constraints must return residuals where feasible means ``g(x) <= 0``.
    Feasible points are preferred to infeasible points; until one is found,
    the optimizer searches to reduce aggregate constraint violation.

    The implementation uses only the Python standard library. It is intended
    for black-box continuous optimization, not discrete or arbitrary-domain
    problems. Constraint handling is a feasibility-first heuristic, not a
    guarantee that a feasible point exists or will be found.
    """

    _STRATEGIES = _STRATEGY_NAMES

    def __init__(
        self,
        *,
        seed: int | None = None,
        exploration: float = 0.8,
        history_size: int = 64,
        strategy_profile: StrategyProfile | None = None,
        transfer_strength: float = 8.0,
    ) -> None:
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be a finite non-negative number")
        if history_size < 4:
            raise ValueError("history_size must be at least 4")
        if not math.isfinite(transfer_strength) or transfer_strength < 0:
            raise ValueError("transfer_strength must be finite and non-negative")
        if strategy_profile is not None and not isinstance(
            strategy_profile, StrategyProfile
        ):
            raise ValueError("strategy_profile must be a StrategyProfile")
        self._random = random.Random(seed)
        self.exploration = exploration
        self.history_size = history_size
        self.strategy_profile = strategy_profile
        self.transfer_strength = transfer_strength

    def minimize(
        self,
        objective: Objective,
        bounds: Sequence[tuple[float, float]],
        *,
        max_evaluations: int = 1000,
        constraints: Sequence[Constraint] = (),
        constraint_tolerance: float = 1e-8,
        samples_per_candidate: int = 1,
        transfer_context: str | None = None,
    ) -> OptimizationResult:
        """Return the best point found within the objective-call budget.

        Each constraint is an inequality residual ``g(x)``; values at most
        ``constraint_tolerance`` are considered satisfied. Equality
        constraints can be represented as ``abs(h(x)) - tolerance``.
        ``samples_per_candidate`` independent objective calls are averaged
        per proposed point (the final point may use fewer to honor the budget).
        ``transfer_context`` selects a matching task-family profile when
        available, otherwise the profile's global prior is used.
        """
        normalized_bounds = self._validate(bounds, max_evaluations)
        if not math.isfinite(constraint_tolerance) or constraint_tolerance < 0:
            raise ValueError("constraint_tolerance must be finite and non-negative")
        if (
            isinstance(samples_per_candidate, bool)
            or not isinstance(samples_per_candidate, int)
            or samples_per_candidate < 1
        ):
            raise ValueError("samples_per_candidate must be a positive integer")
        if any(not callable(constraint) for constraint in constraints):
            raise ValueError("each constraint must be callable")
        if transfer_context is not None and (
            not isinstance(transfer_context, str) or not transfer_context
        ):
            raise ValueError("transfer_context must be a non-empty string or None")
        dimension = len(normalized_bounds)
        strategies = {}
        profile_entries = (
            self.strategy_profile.for_context(transfer_context)
            if self.strategy_profile is not None
            else {}
        )
        for name in self._STRATEGIES:
            prior = (
                profile_entries.get(name)
                if self.transfer_strength > 0
                else None
            )
            strategies[name] = _Strategy(
                name=name,
                prior_mean_reward=prior.mean_reward if prior else 0.0,
                prior_weight=min(self.transfer_strength, prior.observations)
                if prior
                else 0.0,
                scale=prior.scale if prior else 0.18,
            )
        archive: list[tuple[tuple[float, ...], float]] = []
        best_x: tuple[float, ...] | None = None
        best_value = math.inf
        best_violation = math.inf
        best_feasible = False
        best_samples = 0
        best_std_error = math.inf
        evaluations = 0

        def evaluate(point: tuple[float, ...]) -> float:
            nonlocal best_x, best_value, best_violation, best_feasible
            nonlocal best_samples, best_std_error, evaluations
            actual_point = tuple(
                lower + coordinate * (upper - lower)
                for coordinate, (lower, upper) in zip(point, normalized_bounds)
            )
            sample_count = min(samples_per_candidate, max_evaluations - evaluations)
            observations: list[float] = []
            for _ in range(sample_count):
                observations.append(float(objective(actual_point)))
                evaluations += 1
            if any(not math.isfinite(observation) for observation in observations):
                value = math.inf
                std_error = math.inf
            else:
                value = statistics.fmean(observations)
                std_error = (
                    statistics.stdev(observations) / math.sqrt(sample_count)
                    if sample_count > 1
                    else math.inf
                )
            constraint_values = [float(constraint(actual_point)) for constraint in constraints]
            if any(not math.isfinite(residual) for residual in constraint_values):
                violation = math.inf
            else:
                violation = sum(
                    max(0.0, residual - constraint_tolerance)
                    for residual in constraint_values
                )
            feasible = violation == 0.0
            archive.append((point, value))
            if len(archive) > self.history_size:
                del archive[0]
            if best_x is None:
                best_x, best_value, best_violation, best_feasible, best_samples, best_std_error = (
                    point,
                    value,
                    violation,
                    feasible,
                    sample_count,
                    std_error,
                )
            elif feasible and (not best_feasible or value < best_value):
                best_x, best_value, best_violation, best_feasible, best_samples, best_std_error = (
                    point,
                    value,
                    violation,
                    True,
                    sample_count,
                    std_error,
                )
            elif not best_feasible and not feasible and violation < best_violation:
                best_x, best_value, best_violation = point, value, violation
                best_samples, best_std_error = sample_count, std_error
            return value

        # Seed the archive centrally, then cover the box randomly within budget.
        initial_budget = min(max_evaluations, 4 * samples_per_candidate)
        evaluate(tuple(0.5 for _ in range(dimension)))
        while evaluations < initial_budget:
            evaluate(tuple(self._random.random() for _ in range(dimension)))

        while evaluations < max_evaluations:
            strategy = self._select_strategy(strategies, evaluations)
            assert best_x is not None
            before = best_value
            before_violation = best_violation
            before_feasible = best_feasible
            candidate = self._propose(strategy, best_x, archive, dimension)
            evaluate(candidate)
            if best_feasible and not before_feasible:
                reward = 1.0
            elif best_feasible and before_feasible and best_value < before:
                reward = 1.0 if not math.isfinite(before) else min(
                    1.0, (before - best_value) / (abs(before) + 1.0)
                )
            elif not best_feasible and not before_feasible and best_violation < before_violation:
                reward = 1.0 if not math.isfinite(before_violation) else min(
                    1.0,
                    (before_violation - best_violation) / (before_violation + 1.0),
                )
            else:
                reward = 0.0
            strategy.update(reward)

        assert best_x is not None
        actual_best = tuple(
            lower + coordinate * (upper - lower)
            for coordinate, (lower, upper) in zip(best_x, normalized_bounds)
        )
        return OptimizationResult(
            x=actual_best,
            value=best_value,
            evaluations=evaluations,
            strategy_uses={name: state.trials for name, state in strategies.items()},
            strategy_successes={
                name: state.successes for name, state in strategies.items()
            },
            feasible=best_feasible,
            constraint_violation=best_violation,
            objective_samples=best_samples,
            objective_std_error=best_std_error,
            strategy_reward_means={
                name: state.reward_sum / state.trials if state.trials else 0.0
                for name, state in strategies.items()
            },
            strategy_scales={name: state.scale for name, state in strategies.items()},
        )

    @staticmethod
    def _validate(
        bounds: Sequence[tuple[float, float]], max_evaluations: int
    ) -> tuple[tuple[float, float], ...]:
        if not bounds:
            raise ValueError("bounds must contain at least one (lower, upper) pair")
        if isinstance(max_evaluations, bool) or max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer")
        if not isinstance(max_evaluations, int):
            raise ValueError("max_evaluations must be a positive integer")
        normalized: list[tuple[float, float]] = []
        for pair in bounds:
            if len(pair) != 2:
                raise ValueError("each bound must be a (lower, upper) pair")
            lower, upper = float(pair[0]), float(pair[1])
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise ValueError("bounds must be finite and satisfy lower < upper")
            normalized.append((lower, upper))
        return tuple(normalized)

    def _select_strategy(
        self, strategies: dict[str, _Strategy], evaluations: int
    ) -> _Strategy:
        for strategy in strategies.values():
            if strategy.trials == 0 and strategy.prior_weight == 0:
                return strategy
        return max(
            strategies.values(),
            key=lambda strategy: strategy.mean_reward
            + self.exploration
            * math.sqrt(
                math.log(evaluations + 1)
                / (strategy.trials + strategy.prior_weight)
            ),
        )

    def _propose(
        self,
        strategy: _Strategy,
        best: tuple[float, ...],
        archive: list[tuple[tuple[float, ...], float]],
        dimension: int,
    ) -> tuple[float, ...]:
        rng = self._random
        scale = strategy.scale

        if strategy.name == "gaussian":
            point = [value + rng.gauss(0.0, scale) for value in best]
        elif strategy.name == "differential" and len(archive) >= 3:
            parents = rng.sample(archive, 3)
            first, second, third = (entry[0] for entry in parents)
            crossover = rng.randrange(dimension)
            point = [
                first[index] + 0.7 * (second[index] - third[index])
                if index == crossover or rng.random() < 0.65
                else best[index]
                for index in range(dimension)
            ]
        elif strategy.name == "coordinate":
            point = list(best)
            index = rng.randrange(dimension)
            point[index] += rng.choice((-1.0, 1.0)) * scale
        elif strategy.name == "restart":
            if rng.random() < 0.35:
                point = [rng.random() for _ in range(dimension)]
            else:
                point = [value + rng.gauss(0.0, scale * 1.8) for value in best]
        else:
            point = [value + rng.gauss(0.0, scale) for value in best]

        return tuple(min(1.0, max(0.0, value)) for value in point)
