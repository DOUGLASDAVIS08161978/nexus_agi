import hashlib
import pytest

from supernova.evolution import Candidate, Evaluation, EvolutionArchive, StrategyBandit, dominates


def ev(q, g, m=0.8, s=0.9, e=0.7, **flags):
    return Evaluation(q, g, m, s, e,
        flags.get("tests_passed", True),
        flags.get("independent_tests_passed", True),
        flags.get("holdout_fresh", True),
        flags.get("provenance_verified", True),
        flags.get("evaluator_version", "eval-1"))


def candidate(cid, score, parent=None):
    return Candidate(cid, parent, "test-strategy", hashlib.sha256(cid.encode()).hexdigest(), score)


def test_rejects_candidate_without_independent_verification():
    archive = EvolutionArchive()
    with pytest.raises(ValueError, match="evidence gates"):
        archive.add(candidate("bad", ev(.9, .9, independent_tests_passed=False)))


def test_pareto_frontier_preserves_tradeoffs():
    archive = EvolutionArchive()
    archive.add(candidate("a", ev(.9, .6)))
    archive.add(candidate("b", ev(.6, .95)))
    archive.add(candidate("c", ev(.5, .5)))
    assert {x.candidate_id for x in archive.frontier()} == {"a", "b"}


def test_dominance_requires_all_dimensions_no_worse():
    a = candidate("a", ev(.9, .9))
    b = candidate("b", ev(.8, .8))
    assert dominates(a, b)
    assert not dominates(b, a)


def test_parent_must_exist_and_lineage_is_reproducible():
    archive = EvolutionArchive()
    with pytest.raises(ValueError, match="parent"):
        archive.add(candidate("child", ev(.9, .9), "missing"))
    archive.add(candidate("root", ev(.7, .7)))
    archive.add(candidate("child", ev(.8, .8), "root"))
    assert archive.lineage("child") == ["root", "child"]


def test_duplicate_candidate_ids_rejected():
    archive = EvolutionArchive()
    archive.add(candidate("same", ev(.7, .7)))
    with pytest.raises(ValueError, match="already exists"):
        archive.add(candidate("same", ev(.8, .8)))


def test_metrics_must_be_finite_and_bounded():
    archive = EvolutionArchive()
    with pytest.raises(ValueError, match="quality"):
        archive.add(candidate("nan", ev(float("nan"), .7)))


def test_ucb_initializes_each_strategy_before_exploitation():
    bandit = StrategyBandit(["repair", "refactor", "test"])
    assert len({bandit.choose(), bandit.choose(), bandit.choose()}) == 3
    bandit.update("repair", True)
    assert bandit.snapshot()["repair"]["successes"] == 1


def test_ucb_rejects_unknown_strategy():
    bandit = StrategyBandit(["repair"])
    with pytest.raises(KeyError):
        bandit.update("unknown", True)


def test_summary_counts_only_admitted_candidates():
    archive = EvolutionArchive()
    archive.add(candidate("a", ev(.8, .8)))
    assert archive.summary()["candidate_count"] == 1
    assert archive.summary()["frontier_ids"] == ["a"]
