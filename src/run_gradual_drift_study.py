"""Evaluate sustained-residual detection under abrupt and gradual coefficient drift.

Synthetic detector study with a frozen nominal model. Not thermal hardware validation.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from online_rls import MultiOutputRLS


def _data(seed,kind,n_features=8,n_outputs=3):
    rng=np.random.default_rng(seed); w=rng.normal(0,.35,(n_features,n_outputs))
    xtr=rng.normal(size=(600,n_features)); ytr=xtr@w+rng.normal(0,.05,(600,n_outputs))
    xv=rng.normal(size=(300,n_features)); yv=xv@w+rng.normal(0,.05,(300,n_outputs))
    xs=rng.normal(size=(500,n_features)); delta=rng.normal(0,.45,(4,n_outputs))
    ys=np.empty((500,n_outputs)); onset=250
    for i,x in enumerate(xs):
        if kind=="abrupt": fraction=float(i>=onset)
        elif kind=="ramp50": fraction=np.clip((i-onset)/50,0,1)
        elif kind=="ramp100": fraction=np.clip((i-onset)/100,0,1)
        else: raise ValueError("unknown drift kind")
        ys[i]=x@(w+np.vstack([delta,np.zeros((n_features-4,n_outputs))])*fraction)+rng.normal(0,.05,n_outputs)
    # Isolated spikes test that persistence suppresses one-off anomalies.
    spike=np.zeros(500,dtype=bool); spike[rng.choice(np.arange(500),size=20,replace=False)]=True
    ys[spike]+=rng.normal(0,2.0,(spike.sum(),n_outputs))
    return xtr,ytr,xv,yv,xs,ys,spike


def run_gradual_drift_study(*,seeds=None,output_dir="data/experiments/gradual_drift"):
    seeds=[2026,2027,2028] if seeds is None else list(seeds)
    if not seeds or len(set(seeds))!=len(seeds): raise ValueError("seeds must be non-empty and unique")
    rows=[]; kinds=("abrupt","ramp50","ramp100")
    for seed in seeds:
      for kind in kinds:
        xtr,ytr,xv,yv,xs,ys,spikes=_data(seed,kind)
        scaler=StandardScaler().fit(xtr); xtr,xv,xs=map(scaler.transform,(xtr,xv,xs))
        model=MultiOutputRLS(xtr.shape[1],ytr.shape[1],forgetting_factor=.995,delta=100.); model.fit(xtr,ytr)
        threshold=max(float(np.quantile(np.mean(np.abs(yv-model.predict(xv)),axis=1),.99)),1e-6)
        residual=np.mean(np.abs(ys-model.predict(xs)),axis=1)
        for hold in (3,5,8):
          streak=0; detected=None
          for i,value in enumerate(residual):
            streak=streak+1 if value>threshold else 0
            if streak>=hold: detected=i-hold+1; break
          false_alarm=detected is not None and detected<250
          delay=None if detected is None or detected<250 else detected-250
          rows.append({"seed":seed,"drift":kind,"persistence":hold,"threshold":threshold,
            "detection_step":detected,"false_alarm_before_onset":bool(false_alarm),
            "detection_delay_from_onset":delay,"spikes_in_nominal_phase":int(spikes[:250].sum())})
    summary=[]
    for kind in kinds:
      for hold in (3,5,8):
        group=[r for r in rows if r["drift"]==kind and r["persistence"]==hold]
        delays=[r["detection_delay_from_onset"] for r in group if r["detection_delay_from_onset"] is not None]
        summary.append({"drift":kind,"persistence":hold,
          "false_alarm_seeds":sum(r["false_alarm_before_onset"] for r in group),
          "detected_seeds":len(delays),"missed_shifts":len(group)-len(delays),
          "mean_detection_delay":float(np.mean(delays)) if delays else None})
    report={"experiment":"abrupt_vs_gradual_drift_detection","seeds":seeds,
      "shift_onset":250,"stream_steps":500,"threshold_quantile":.99,
      "summary":summary,"per_seed":rows,
      "limitations":["Synthetic regression only; not thermal simulator or hardware validation.",
       "Frozen nominal model isolates detector response but does not model online adaptation.",
       "A single threshold quantile is used; Stage 9 explored quantile sensitivity.",
       "Injected spikes and coefficient drift are simplified anomaly models."]}
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"gradual_drift_metrics.json").write_text(json.dumps(report,indent=2))
    lines=["# Abrupt versus gradual drift detection","",
      "| Drift | Persistence | False-alarm seeds | Detected | Missed | Mean delay |",
      "|---|---:|---:|---:|---:|---:|"]
    for r in summary:
      d="—" if r["mean_detection_delay"] is None else f'{r["mean_detection_delay"]:.1f}'
      lines.append(f'| {r["drift"]} | {r["persistence"]} | {r["false_alarm_seeds"]} | {r["detected_seeds"]} | {r["missed_shifts"]} | {d} |')
    lines+=["","## Limitations"]+["- "+v for v in report["limitations"]]
    (out/"gradual_drift_report.md").write_text("\n".join(lines)+"\n")
    return report


def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--seeds",type=int,nargs="+",default=[2026,2027,2028]); p.add_argument("--out",default="data/experiments/gradual_drift")
 a=p.parse_args(); print(json.dumps(run_gradual_drift_study(seeds=a.seeds,output_dir=a.out)["summary"],indent=2))
if __name__=="__main__": main()
