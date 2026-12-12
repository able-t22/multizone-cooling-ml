"""Detect partial cooling-effectiveness loss invisible to RPM-only monitoring.

Synthetic simulator experiment: train a nominal one-step thermal predictor, then
compare debounced thermal-residual detection with tachometer-only detection.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from thermal_sim import ThermalSimulator, SimConfig
from tachometer import TachometerMonitor

TEMP=[f"temperature_zone_{i}" for i in range(1,4)]
RPM=[f"fan_{i}_rpm" for i in range(1,4)]
HEAT=[f"workload_zone_{i}" for i in range(1,4)]
FEATURES=TEMP+RPM+HEAT+["ambient_temperature"]


def _run(seed, steps, degradation=None, onset=None, noise=0.05):
    sim=ThermalSimulator(seed=seed,config=SimConfig(sensor_noise_std=noise))
    rng=np.random.default_rng(seed+77)
    rows=[]
    monitor=TachometerMonitor(3,fault_debounce=3)
    detected_at=None
    tachometer_detected_at=None
    consecutive=0
    residuals=[]
    commands=np.array([75.,75.,75.])
    for t in range(steps):
        if t%20==0:
            heat=rng.uniform(.25,1.15,size=3)
        if degradation is not None and onset is not None and t>=onset:
            # Cooling effectiveness changes, while the fan motor/RPM remains healthy.
            sim.fan_effect[:,1]=np.array([.025,.110,.020])*degradation
        before=np.asarray([sim.measure_temperatures()[i] for i in range(3)])
        row=sim.step(commands,heat)
        features=np.array([row[c] for c in TEMP+RPM+HEAT]+[row["ambient_temperature"]],dtype=float)
        target=np.array([row[c] for c in TEMP])-before
        rows.append((features,target,row["fan_2_rpm"]))
        status=monitor.update(commands,np.array([row[c] for c in RPM]))
        if any(status.faulted) and tachometer_detected_at is None:
            tachometer_detected_at=t
    return rows,tachometer_detected_at


def _collect_nominal(seed, runs, steps):
    features=[]; targets=[]
    for run in range(runs):
        rows,_=_run(seed+run*101,steps)
        features.extend(x for x,_,_ in rows)
        targets.extend(y for _,y,_ in rows)
    return np.asarray(features),np.asarray(targets)


def run_partial_degradation_study(*,seeds=None,training_runs=12,training_steps=250,
                                  test_steps=350,onset=150,persistence=5,
                                  quantile=.99,output_dir="data/experiments/stage13_partial_degradation"):
    seeds=[2026,2027,2028,2029,2030] if seeds is None else list(seeds)
    if len(seeds)<2 or len(set(seeds))!=len(seeds): raise ValueError("need at least two unique seeds")
    if training_runs<4 or training_steps<30 or test_steps<=onset or onset<1: raise ValueError("invalid run lengths")
    if persistence<1 or not .5<quantile<1: raise ValueError("invalid detector settings")
    all_rows=[]
    for seed in seeds:
        x,y=_collect_nominal(seed,training_runs,training_steps)
        scaler=StandardScaler().fit(x)
        model=Ridge(alpha=1.0).fit(scaler.transform(x),y)
        # Independent nominal calibration run.
        cal,_=_run(seed+900001,training_steps)
        cal_x=np.asarray([r[0] for r in cal]); cal_y=np.asarray([r[1] for r in cal])
        cal_res=np.linalg.norm(cal_y-model.predict(scaler.transform(cal_x)),axis=1)
        threshold=float(np.quantile(cal_res,quantile))
        for severity in (0.75,0.50,0.25):
            rows,tach_at=_run(seed+900101,test_steps,degradation=severity,onset=onset)
            residuals=[]
            for feat,target,_ in rows:
                pred=model.predict(scaler.transform(feat.reshape(1,-1)))[0]
                residuals.append(float(np.linalg.norm(target-pred)))
            streak=0; thermal_at=None
            for t,resid in enumerate(residuals):
                if t<onset: continue
                streak=streak+1 if resid>threshold else 0
                if streak>=persistence:
                    thermal_at=t-persistence+1
                    break
            rpm_pre=np.mean([r[2] for r in rows[:onset]])
            rpm_post=np.mean([r[2] for r in rows[onset:]])
            all_rows.append({
                "seed":seed,"fan_index":1,"cooling_effectiveness_scale":severity,
                "threshold":threshold,"tachometer_detection_step":tach_at,
                "thermal_residual_detection_step":thermal_at,
                "thermal_detection_delay":None if thermal_at is None else thermal_at-onset,
                "pre_shift_mean_rpm":float(rpm_pre),"post_shift_mean_rpm":float(rpm_post),
                "mean_pre_shift_residual":float(np.mean(residuals[:onset])),
                "mean_post_shift_residual":float(np.mean(residuals[onset:])),
                "false_alarm_before_onset":any(v>threshold for v in residuals[:onset]),
            })
    summary=[]
    for severity in (.75,.50,.25):
        group=[r for r in all_rows if r["cooling_effectiveness_scale"]==severity]
        delays=[r["thermal_detection_delay"] for r in group if r["thermal_detection_delay"] is not None]
        summary.append({
            "cooling_effectiveness_scale":severity,"runs":len(group),
            "thermal_detected_runs":len(delays),"thermal_missed_runs":len(group)-len(delays),
            "mean_detection_delay":None if not delays else float(np.mean(delays)),
            "tachometer_detected_runs":sum(r["tachometer_detection_step"] is not None for r in group),
            "false_alarm_runs":sum(r["false_alarm_before_onset"] for r in group),
            "mean_pre_shift_rpm":float(np.mean([r["pre_shift_mean_rpm"] for r in group])),
            "mean_post_shift_rpm":float(np.mean([r["post_shift_mean_rpm"] for r in group])),
            "mean_post_shift_residual":float(np.mean([r["mean_post_shift_residual"] for r in group])),
        })
    report={
        "experiment":"partial_cooling_effectiveness_loss_detection",
        "seeds":seeds,"training_runs_per_seed":training_runs,"training_steps":training_steps,
        "test_steps":test_steps,"shift_onset":onset,"persistence":persistence,
        "calibration_quantile":quantile,"scenario":"fan 2 airflow effectiveness degrades; RPM response remains nominal",
        "summary":summary,"per_run":all_rows,
        "limitations":[
            "Synthetic simulator only; fan effectiveness is directly altered in the model.",
            "RPM-only monitor observes motor speed, not delivered airflow or heat-transfer effectiveness.",
            "Thermal residual detector is a simple threshold baseline, not a validated fault diagnosis system.",
            "No real fan, airflow sensor, hardware, or operational safety evidence."
        ]}
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"partial_degradation_metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    lines=["# Partial cooling degradation detection","",
           "| Cooling effectiveness | Thermal detections | Missed | Mean delay | RPM detections | False alarm runs |",
           "|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f'| {r["cooling_effectiveness_scale"]:.2f} | {r["thermal_detected_runs"]}/{r["runs"]} | {r["thermal_missed_runs"]} | {r["mean_detection_delay"]} | {r["tachometer_detected_runs"]}/{r["runs"]} | {r["false_alarm_runs"]} |')
    lines += ["","## Limitations"]+["- "+v for v in report["limitations"]]
    (out/"partial_degradation_report.md").write_text("\n".join(lines)+"\n")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[2026,2027,2028,2029,2030])
    p.add_argument("--training-runs",type=int,default=12)
    p.add_argument("--training-steps",type=int,default=250)
    p.add_argument("--test-steps",type=int,default=350)
    p.add_argument("--onset",type=int,default=150)
    p.add_argument("--persistence",type=int,default=5)
    p.add_argument("--quantile",type=float,default=.99)
    p.add_argument("--out",default="data/experiments/stage13_partial_degradation")
    a=p.parse_args()
    result=run_partial_degradation_study(seeds=a.seeds,training_runs=a.training_runs,
      training_steps=a.training_steps,test_steps=a.test_steps,onset=a.onset,
      persistence=a.persistence,quantile=a.quantile,output_dir=a.out)
    print(json.dumps(result["summary"],indent=2))


if __name__=="__main__": main()
