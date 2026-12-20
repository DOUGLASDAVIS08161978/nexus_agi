import pytest
from supernova.long_horizon import RevisionLedger, TaskOutcome
from supernova.mutation import MutationCampaign, MutationResult, replace_once

def test_long_horizon_detects_regression_and_recovery():
    ledger=RevisionLedger(); a=ledger.record_revision("r1",[TaskOutcome("A",True),TaskOutcome("B",True)])
    assert a["regressions"]==[]
    b=ledger.record_revision("r2",[TaskOutcome("A",False,tests_total=4,tests_failed=1),TaskOutcome("B",True)])
    assert b["regressions"]==["A"]
    c=ledger.record_revision("r3",[TaskOutcome("A",True),TaskOutcome("B",True)])
    assert c["recoveries"]==["A"] and ledger.summary()["total_regressions"]==1

def test_ledger_rejects_duplicate_revision_and_task():
    l=RevisionLedger(); l.record_revision("x",[TaskOutcome("a",True)])
    with pytest.raises(ValueError): l.record_revision("x",[])
    with pytest.raises(ValueError): l.record_revision("y",[TaskOutcome("a",True),TaskOutcome("a",False)])

def test_task_outcome_validates_metrics():
    with pytest.raises(ValueError): TaskOutcome("a",True,duration_seconds=-1).validate()
    with pytest.raises(ValueError): TaskOutcome("a",True,tests_total=2,tests_failed=1).validate()

def test_mutation_campaign_score():
    c=MutationCampaign("campaign-1"); d=c.digest("return 1")
    c.record(MutationResult("m1",d,True,True,"independent-v1")); c.record(MutationResult("m2",d,True,False,"independent-v1"))
    assert c.summary()["mutation_score"]==0.5 and c.summary()["survived"]==1

def test_mutation_result_rejects_impossible_kill():
    with pytest.raises(ValueError): MutationCampaign("x").record(MutationResult("m","a"*64,False,True,"suite"))

def test_replace_once_is_deterministic_and_strict():
    mutate=replace_once("return 1","return 2")
    assert mutate("def f(): return 1")=="def f(): return 2"
    with pytest.raises(ValueError): mutate("return 1; return 1")

def test_empty_campaign_has_no_fake_score():
    assert MutationCampaign("empty").summary()["mutation_score"] is None
