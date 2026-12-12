"""Calibrate sustained-residual drift detection against false alarms and delay.

Detector-only synthetic study: a frozen nominal model is evaluated under
nominal noise, isolated corrupted observations, and an abrupt coefficient
shift. It does not claim thermal-hardware validation.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from online_rls import MultiOutputRLS


def _dataset(seed: int, n_features: int = 8, n_outputs: int = 3):
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.35,(n_features,n_outputs))
    xtr=rng.normal(size=(600,n_features)); ytr=xtr@w+rng.normal(0,.05,(600,n_outputs))
    xv=rng.normal(size=(300,n_features)); yv=xv@w+rng.normal(0,.05,(300,n_outputs))
    xs=rng.normal(size=(500,n_features))
    shifted=w.copy(); shifted[:4]+=rng.normal(0,.45,(4,n_outputs))
    ys=np.empty((500,n_outputs))
    for i,x in enumerate(xs):
        active=shifted if i>=250 else w
        ys[i]=x@active+rng.normal(0,.05,n_outputs)
    corrupt=np.zeros(500,dtype=bool)
    # Include isolated nominal-phase spikes and post-shift corruption.
    corrupt[rng.choice(np.arange(500),size=25,replace=False)]=True
    ys[corrupt]+=rng.normal(0,3,(corrupt.sum(),n_outputs))
    return xtr,ytr,xv,yv,xs,ys,corrupt


def run_calibration_study(*,seeds=None,output_dir="data/experiments/drift_detection_calibration"):
    seeds=[2026,2027,2028] if seeds is None else list(seeds)
    if not seeds or len(set(seeds))!=len(seeds): raise ValueError("seeds must be non-empty and unique")
    quantiles=(.95,.99,.995); persistence=(3,5,8); rows=[]
    for seed in seeds:
        xtr,ytr,xv,yv,xs,ys,corrupt=_dataset(seed)
        scaler=StandardScaler().fit(xtr)
        xtr,xv,xs=map(scaler.transform,(xtr,xv,xs))
        model=MultiOutputRLS(xtr.shape[1],ytr.shape[1],forgetting_factor=.995,delta=100.)
        model.fit(xtr,ytr)
        val_res=np.mean(np.abs(yv-model.predict(xv)),axis=1)
        stream_res=np.mean(np.abs(ys-model.predict(xs)),axis=1)
        for q in quantiles:
            threshold=max(float(np.quantile(val_res,q)),1e-6)
            for hold in persistence:
                streak=0; detected=None
                for i,value in enumerate(stream_res):
                    streak=streak+1 if value>threshold else 0
                    if streak>=hold:
                        detected=i-hold+1; break
                false_alarm=detected is not None and detected<250
                delay=None if detected is None or detected<250 else detected-250
                rows.append({"seed":seed,"quantile":q,"persistence":hold,"threshold":threshold,
                  "detection_step":detected,"false_alarm_before_shift":bool(false_alarm),
                  "detection_delay":delay,"corrupted_points_before_shift":int(corrupt[:250].sum())})
    configs=[]
    for q in quantiles:
      for hold in persistence:
        group=[r for r in rows if r["quantile"]==q and r["persistence"]==hold]
        delays=[r["detection_delay"] for r in group if r["detection_delay"] is not None]
        configs.append({"quantile":q,"persistence":hold,
          "false_alarm_seeds":sum(r["false_alarm_before_shift"] for r in group),
          "detected_seeds":len(delays),"mean_detection_delay":float(np.mean(delays)) if delays else None,
          "missed_shifts":len(group)-len(delays)})
    report={"experiment":"drift_detector_threshold_persistence_calibration","seeds":seeds,
      "shift_step":250,"stream_steps":500,"configurations":configs,"per_seed":rows,
      "limitations":["Synthetic regression only; not thermal simulator or hardware validation.",
       "Frozen-model residuals isolate detector calibration and do not model closed-loop adaptation.",
       "Thresholds are calibrated on a finite nominal validation sample; field calibration is required.",
       "Corruption and drift are simplified and do not represent validated sensor-fault processes."]}
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"drift_calibration_metrics.json").write_text(json.dumps(report,indent=2))
    lines=["# Drift detector calibration study","",
      "| Validation quantile | Persistence | False-alarm seeds | Detected seeds | Mean detection delay | Missed shifts |",
      "|---:|---:|---:|---:|---:|---:|"]
    for r in configs:
      delay="—" if r["mean_detection_delay"] is None else f'{r["mean_detection_delay"]:.1f}'
      lines.append(f'| {r["quantile"]:.3f} | {r["persistence"]} | {r["false_alarm_seeds"]} | {r["detected_seeds"]} | {delay} | {r["missed_shifts"]} |')
    lines+=["","## Limitations"]+["- "+x for x in report["limitations"]]
    (out/"drift_calibration_report.md").write_text("\n".join(lines)+"\n")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--seeds",type=int,nargs="+",default=[2026,2027,2028]); p.add_argument("--out",default="data/experiments/drift_detection_calibration")
    a=p.parse_args(); print(json.dumps(run_calibration_study(seeds=a.seeds,output_dir=a.out)["configurations"],indent=2))
if __name__=="__main__": main()
