"""OMEGA Iteration 14: bounded recursive improvement with rolling verification.

Candidates are immutable parameter configurations, not self-modifying source code.
Promotion requires disjoint rolling holdouts, a paired bootstrap interval, stress
regression checks, and hard invariants. Synthetic research harness only.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib, json
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    parent_id: str | None
    global_gain: float
    context_gain: float
    shrinkage: float

    @classmethod
    def build(cls, parent_id, global_gain, context_gain, shrinkage):
        p = {"parent_id": parent_id, "global_gain": round(float(global_gain), 8),
             "context_gain": round(float(context_gain), 8), "shrinkage": round(float(shrinkage), 8)}
        cid = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
        return cls(candidate_id=cid, **p)


def dataset(seed, n, cue_noise, drift=0.0):
    r = np.random.default_rng(seed)
    b = np.array([-2.0, -0.5, 1.0, 2.5]) + drift * np.array([1, -1, 1, -1])
    x = r.normal(0, 2, n)
    c = r.integers(0, 4, n)
    y = 0.8*x + b[c] + r.normal(0, .8, n)
    cue = c.copy()
    for i in np.flatnonzero(r.random(n) < cue_noise):
        cue[i] = r.choice([v for v in range(4) if v != c[i]])
    return x, c, cue, y


def score(candidate, seed, cue_noise, drift=0.0):
    x,c,cue,y = dataset(seed, 700, cue_noise, drift)
    xt,ct,cuet,yt = dataset(seed+1_000_003, 500, cue_noise, drift)
    residual = y - .8*x
    gb = float(residual.mean())
    counts = np.bincount(c, minlength=4).astype(float)
    sums = np.bincount(c, weights=residual, minlength=4)
    raw = np.divide(sums, counts, out=np.full(4,gb), where=counts>0)
    local = (counts*raw + candidate.shrinkage*gb)/(counts+candidate.shrinkage)
    pred = .8*xt + candidate.global_gain*gb + candidate.context_gain*local[cuet]
    return (pred-yt)**2, pred


def bootstrap_ci(values, seed=20261219, samples=4000):
    r=np.random.default_rng(seed); n=len(values)
    boot=np.array([np.mean(values[r.integers(0,n,n)]) for _ in range(samples)])
    return [float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]


class RecursiveImprovementLab:
    def __init__(self, journal_path):
        self.path=Path(journal_path); self.path.parent.mkdir(parents=True,exist_ok=True)
        self.baseline=Candidate.build(None,0,0,8)
        self.active=self.baseline; self.history=[self.baseline]
        self._log({"event":"initialized","baseline":asdict(self.baseline)})

    def _log(self, record):
        with self.path.open("a",encoding="utf-8") as f:
            f.write(json.dumps(record,sort_keys=True)+"\\n")

    def propose(self, seeds):
        seeds=list(seeds)
        configs=[Candidate.build(self.active.candidate_id,g,c,s)
                 for g in (0,.5,.8,1,1.2) for c in (0,.5,.8,1,1.2) for s in (2,8,20)]
        base=np.mean([score(self.active,k,.10)[0].mean() for k in seeds])
        scored=[(np.mean([score(c,k,.10)[0].mean() for k in seeds]),c) for c in configs]
        best_value,best=min(scored,key=lambda z:z[0])
        rec={"event":"candidate_proposed","candidate":asdict(best),"grid_size":len(configs),
             "validation_baseline_mse":float(base),"validation_candidate_mse":float(best_value)}
        self._log(rec); return best,rec

    def verify_and_promote(self,candidate,seeds,min_gain=.01,max_stress_ratio=1.10):
        seeds=list(seeds)
        if len(seeds)<5: raise ValueError("At least five independent rolling windows are required.")
        gains=[]; stress=[]; finite=True; max_abs=0.0
        for k in seeds:
            b,bp=score(self.active,k,.10)
            q,qp=score(candidate,k,.10)
            gains.append(float(b.mean()-q.mean()))
            finite &= bool(np.isfinite(q).all() and np.isfinite(qp).all())
            max_abs=max(max_abs,float(np.abs(qp).max()))
            bs,_=score(self.active,k+50000,.35,.25)
            qs,_=score(candidate,k+50000,.35,.25)
            stress.append(float(qs.mean()/max(b s.mean(),1e-9)) if False else float(qs.mean()/max(bs.mean(),1e-9)))
        gains=np.asarray(gains); mean_gain=float(gains.mean()); ci=bootstrap_ci(gains,len(seeds)+20261219)
        baseline_mean=float(np.mean([score(self.active,k,.10)[0].mean() for k in seeds]))
        rel=mean_gain/max(baseline_mean,1e-9); worst=float(max(stress))
        checks={"finite_outputs":finite,"bounded_predictions":max_abs<=25,
                "parameter_bounds":0<=candidate.global_gain<=1.5 and 0<=candidate.context_gain<=1.5 and .1<=candidate.shrinkage<=30,
                "stress_regression_guard":worst<=max_stress_ratio}
        passed=all(checks.values()) and ci[0]>0 and rel>=min_gain
        rec={"event":"promotion_decision","candidate":asdict(candidate),"active_before":self.active.candidate_id,
             "rolling_windows":len(seeds),"mean_paired_gain_mse":mean_gain,"relative_gain":rel,
             "paired_bootstrap_95pct_ci":ci,"worst_stress_regression_ratio":worst,
             "constraints":checks,"decision":"promoted" if passed else "rejected"}
        self._log(rec)
        if passed: self.active=candidate; self.history.append(candidate)
        return rec

    def rollback(self):
        if len(self.history)<2: return {"event":"rollback","decision":"not_available"}
        old=self.history.pop(); self.active=self.history[-1]
        rec={"event":"rollback","removed":old.candidate_id,"restored":self.active.candidate_id}
        self._log(rec); return rec


def run_experiment(runs=20,journal_path="omega_iteration_14.jsonl"):
    if not 5<=runs<=100: raise ValueError("runs must be between 5 and 100")
    lab=RecursiveImprovementLab(journal_path)
    candidate,proposal=lab.propose(range(10000,10000+runs))
    decision=lab.verify_and_promote(candidate,range(90000,90000+runs))
    return {"experiment":"OMEGA Iteration 14 — rolling verification and guarded recursive improvement",
            "runs":runs,"baseline_id":lab.baseline.candidate_id,"candidate":asdict(candidate),
            "proposal":proposal,"verification":decision,"active_after_decision":lab.active.candidate_id,
            "journal":str(lab.path),
            "limitations":["Synthetic additive-context task only.",
             "Only bounded numeric policy parameters evolve; source code and model weights are not self-modified.",
             "Bootstrap intervals are empirical gates, not guarantees under arbitrary distribution shift.",
             "Stress suite is narrow and requires expansion before real deployment.",
             "No claim of AGI, consciousness, or autonomous scientific discovery."]}


if __name__=="__main__":
    print(json.dumps(run_experiment(),indent=2))
