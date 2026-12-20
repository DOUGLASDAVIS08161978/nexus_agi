import hashlib
import pytest
from supernova.evolution import Candidate, Evaluation, EvolutionArchive, StrategyBandit, dominates

def ev(q, g, m=0.8, s=0.9, e=0.7, **flags):
    return Evaluation(q, g, m, s, e, flags.get("tests_passed", True),
        flags.get("independent_tests_passed", True), flags.get("holdout_fresh", True),
        flags.get("provenance_verified", True), flags.get("evaluator_version", "eval-1"))

def candidate(cid, score, parent=None):
    return Candidate(cid, parent, "test-strategy", hashlib.sha256(cid.encode()).hexdigest(), score)

def test_rejects_candidate_without_independent_verification():
    with pytest.raises(ValueError, match="evidence gates"):
        EvolutionArchive().add(candidate("bad", ev(.9, .9, independent_tests_passed=False)))

def test_pareto_frontier_preserves_tradeoffs():
    a=EvolutionArchive(); a.add(candidate("a", ev(.9, .6))); a.add(candidate("b", ev(.6, .95))); a.add(candidate("c", ev(.5, .5)))
    assert {x.candidate_id for x in a.frontier()} == {"a", "b"}

def test_dominance_requires_all_dimensions_no_worse():
    assert dominates(candidate("a", ev(.9,.9)), candidate("b", ev(.8,.8)))
    assert not dominates(candidate("b", ev(.8,.8)), candidate("a", ev(.9,.9)))

def test_parent_must_exist_and_lineage_is_reproducible():
    a=EvolutionArchive()
    with pytest.raises(ValueError, match="parent"): a.add(candidate("child", ev(.9,.9), "missing"))
    a.add(candidate("root", ev(.7,.7))); a.add(candidate("child", ev(.8,.8), "root"))
    assert a.lineage("child") == ["root", "child"]

def test_duplicate_candidate_ids_rejected():
    a=EvolutionArchive(); a.add(candidate("same", ev(.7,.7)))
    with pytest.raises(ValueError, match="already exists"): a.add(candidate("same", ev(.8,.8)))

def test_metrics_must_be_finite_and_bounded():
    with pytest.raises(ValueError, match="quality"): EvolutionArchive().add(candidate("nan", ev(float("nan"), .7)))

def test_ucb_initializes_each_strategy_before_exploitation():
    b=StrategyBandit(["repair", "refactor", "test"])
    chosen=[]
    for _ in range(3):
        strategy=b.choose(); chosen.append(strategy); b.update(strategy, False)
    assert len(set(chosen)) == 3
    b.update("repair", True); assert b.snapshot()["repair"]["successes"] == 1

def test_ucb_rejects_unknown_strategy():
    with pytest.raises(KeyError): StrategyBandit(["repair"]).update("unknown", True)

def test_summary_counts_only_admitted_candidates():
    a=EvolutionArchive(); a.add(candidate("a", ev(.8,.8)))
    assert a.summary()["candidate_count"] == 1 and a.summary()["frontier_ids"] == ["a"]
