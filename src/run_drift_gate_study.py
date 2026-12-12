"""Compare static and drift-aware transactional online RLS update gates."""
from __future__ import annotations
import argparse, json
from collections import deque
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.preprocessing import StandardScaler
from online_rls import MultiOutputRLS


def _make_data(seed: int, n_features: int = 8, n_outputs: int = 3):
    """Generate a deterministic drift-and-corruption stream locally.

    Kept self-contained so this stage does not depend on the isolated Stage 7
    research branch being merged into the development branch.
    """
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.35, size=(n_features, n_outputs))
    x_train = rng.normal(size=(500, n_features))
    y_train = x_train @ weights + rng.normal(0.0, 0.05, (500, n_outputs))
    x_validation = rng.normal(size=(200, n_features))
    y_validation = x_validation @ weights + rng.normal(0.0, 0.05, (200, n_outputs))
    x_stream = rng.normal(size=(400, n_features))
    shifted_weights = weights.copy()
    shifted_weights[:4] += rng.normal(0.0, 0.45, size=(4, n_outputs))
    y_stream = np.empty((400, n_outputs))
    for i, x in enumerate(x_stream):
        active = shifted_weights if i >= 200 else weights
        y_stream[i] = x @ active + rng.normal(0.0, 0.05, n_outputs)
    corrupted = np.zeros(400, dtype=bool)
    corrupted_indices = rng.choice(np.arange(400), size=20, replace=False)
    corrupted[corrupted_indices] = True
    y_stream[corrupted] += rng.normal(0.0, 3.0, size=(corrupted.sum(), n_outputs))
    return x_train, y_train, x_validation, y_validation, x_stream, y_stream, corrupted



def _clone(estimator):
    candidate = MultiOutputRLS(estimator.n_features, estimator.n_outputs,
        forgetting_factor=estimator.forgetting_factor, delta=estimator.delta)
    candidate.set_state(estimator.get_state())
    return candidate


def run_drift_gate_study(*, seeds=None, output_dir="data/experiments/drift_gate"):
    seeds = [2026, 2027, 2028] if seeds is None else list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    per_seed=[]
    for seed in seeds:
        xtr,ytr,xv,yv,xs,ys,corrupt=_make_data(seed)
        scaler=StandardScaler().fit(xtr)
        xtr,xv,xs=map(scaler.transform,(xtr,xv,xs))
        initial=MultiOutputRLS(xtr.shape[1],ytr.shape[1],forgetting_factor=.995,delta=100.)
        initial.fit(xtr,ytr)
        base=initial.get_state()
        frozen=_clone(initial); unconditional=_clone(initial); static=_clone(initial); adaptive=_clone(initial)
        nominal_res=np.abs(yv-initial.predict(xv))
        threshold=float(np.quantile(np.mean(nominal_res,axis=1),.99))
        threshold=max(threshold,1e-6)
        rolling_x=deque(maxlen=100); rolling_y=deque(maxlen=100)
        # Seed the rolling validation memory with independent nominal validation rows.
        for xx,yy in zip(xv[-50:],yv[-50:]):
            rolling_x.append(xx.copy()); rolling_y.append(yy.copy())
        consecutive=0; drift_active=False; drift_start=None
        counters={"drift_activations":0,"corrupt_rejected":0,"corrupt_accepted":0,"candidate_rejections":0}
        traces={k:[] for k in ("frozen","unconditional","static_guard","drift_aware")}
        for i,(x,y) in enumerate(zip(xs,ys)):
            xx=x.reshape(1,-1); yy=y.reshape(1,-1)
            for name,model in (("frozen",frozen),("unconditional",unconditional),("static_guard",static),("drift_aware",adaptive)):
                traces[name].append(float(np.mean(np.abs(y-model.predict(xx)[0]))))
            unconditional.partial_fit(xx,yy)
            # Static gate: fixed nominal validation error must remain within 2%.
            st_pred=static.predict(xx)[0]
            st_candidate=_clone(static); st_candidate.partial_fit(xx,yy)
            base_mae=float(np.mean(np.abs(yv-static.predict(xv))))
            cand_mae=float(np.mean(np.abs(yv-st_candidate.predict(xv))))
            if np.isfinite(cand_mae) and cand_mae <= base_mae*1.02+1e-5:
                static.set_state(st_candidate.get_state())
            # Drift detector uses pre-update innovation; isolated extreme spikes are outliers.
            innovation=float(np.mean(np.abs(y-adaptive.predict(xx)[0])))
            if innovation > threshold:
                consecutive += 1
            else:
                consecutive = 0
            if not drift_active and consecutive >= 5:
                drift_active=True; drift_start=i; counters["drift_activations"]+=1
            if corrupt[i]:
                if innovation > 8.0*threshold:
                    counters["corrupt_rejected"]+=1
                    continue
                counters["corrupt_accepted"]+=1
            # Before drift, use the nominal buffer. After drift, update validation memory
            # with recent accepted observations and judge candidate on that rolling window.
            if innovation > 8.0*threshold:
                continue
            trial_x=list(rolling_x)+[x.copy()]
            trial_y=list(rolling_y)+[y.copy()]
            candidate=_clone(adaptive); candidate.partial_fit(xx,yy)
            vx=np.asarray(trial_x); vy=np.asarray(trial_y)
            before=float(np.mean(np.abs(vy-adaptive.predict(vx))))
            after=float(np.mean(np.abs(vy-candidate.predict(vx))))
            allowance=0.10 if drift_active else 0.02
            if np.isfinite(after) and after <= before*(1.0+allowance)+1e-5:
                adaptive.set_state(candidate.get_state())
                rolling_x.append(x.copy()); rolling_y.append(y.copy())
            else:
                counters["candidate_rejections"]+=1
        def avg(v,a,b): return float(np.mean(v[a:b]))
        row={"seed":seed,"innovation_threshold":threshold,"drift_detection_step":drift_start,
             **counters,"policies":{name:{"pre_shift_mae":avg(vals,0,200),"post_shift_mae":avg(vals,200,400)}
                                     for name,vals in traces.items()}}
        per_seed.append(row)
    names=("frozen","unconditional","static_guard","drift_aware")
    aggregate={name:{phase:float(np.mean([r["policies"][name][phase] for r in per_seed]))
                     for phase in ("pre_shift_mae","post_shift_mae")} for name in names}
    report={"experiment":"drift_aware_transactional_update_gate","seeds":seeds,
      "shift_step":200,"stream_steps":400,"aggregate":aggregate,"per_seed":per_seed,
      "limitations":["Synthetic regression experiment only; not thermal hardware validation.",
      "The drift detector and thresholds are tuned to this synthetic setup and require independent calibration.",
      "A rolling validation buffer can adapt to drift but may admit biased or poisoned observations.",
      "Corruption and regime changes are simplified; no real sensor-fault process is represented."]}
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"drift_gate_metrics.json").write_text(json.dumps(report,indent=2))
    (out/"drift_gate_report.md").write_text("# Drift-aware update gate study\n\n"
      +"\n".join(f"- **{k}**: pre {v['pre_shift_mae']:.5f}; post {v['post_shift_mae']:.5f}" for k,v in aggregate.items())
      +"\n\n## Limitations\n"+"\n".join(f"- {x}" for x in report["limitations"])+"\n")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--seeds",type=int,nargs="+",default=[2026,2027,2028]); p.add_argument("--out",default="data/experiments/drift_gate")
    a=p.parse_args(); print(json.dumps(run_drift_gate_study(seeds=a.seeds,output_dir=a.out)["aggregate"],indent=2))
if __name__=="__main__": main()
