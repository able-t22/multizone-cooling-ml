"""Windowed residual detector calibration on synthetic cooling degradation."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from thermal_sim import ThermalSimulator,SimConfig

T=[f"temperature_zone_{i}" for i in range(1,4)]
R=[f"fan_{i}_rpm" for i in range(1,4)]
H=[f"workload_zone_{i}" for i in range(1,4)]
F=T+R+H+["ambient_temperature"]
def run(seed,n,severity=1.,onset=None):
 s=ThermalSimulator(seed=seed,config=SimConfig(sensor_noise_std=.05));g=np.random.default_rng(seed+77);out=[];h=np.ones(3)*.6
 for t in range(n):
  if t%20==0:h=g.uniform(.25,1.15,3)
  if onset is not None and t>=onset:s.fan_effect[:,1]=np.array([.025,.110,.020])*severity
  old=s.temp.copy();r=s.step([75,75,75],h)
  out.append((np.array([r[k] for k in F]),np.array([r[k] for k in T])-old,float(r[R[1]])))
 return out
def res(m,z,rows):
 return np.array([np.linalg.norm(y-m.predict(z.transform(x.reshape(1,-1)))[0]) for x,y,_ in rows])
def roll(x,w):return np.convolve(x,np.ones(w)/w,mode="valid") if len(x)>=w else np.array([])
def detect(x,threshold,w,p,start):
 a=roll(x,w);streak=0
 for i,v in enumerate(a):
  if i+w-1<start:continue
  streak=streak+1 if v>threshold else 0
  if streak>=p:return i
 return None
def study(seeds=None,training_runs=12,training_steps=250,test_steps=350,onset=150,quantile=.99,persistence=2,out="data/experiments/stage14_windowed_residual"):
 seeds=[2026,2027,2028,2029,2030] if seeds is None else seeds
 if len(seeds)<2 or len(set(seeds))!=len(seeds):raise ValueError("need two unique seeds")
 rows=[]
 for seed in seeds:
  tr=[run(seed+i*101,training_steps) for i in range(training_runs)]
  x=np.concatenate([[a for a,b,c in q] for q in tr]);y=np.concatenate([[b for a,b,c in q] for q in tr])
  z=StandardScaler().fit(x);m=Ridge(alpha=1.).fit(z.transform(x),y)
  cal=res(m,z,run(seed+900001,training_steps))
  for sev in (.75,.5,.25):
   te=run(seed+900101+int(sev*100),test_steps,sev,onset);v=res(m,z,te)
   for w in (1,5,10,20):
    th=float(np.quantile(roll(cal,w),quantile));idx=detect(v,th,w,persistence,onset)
    pre=detect(v,th,w,persistence,onset) if False else None
    # False alarm is evaluated using the same detector restricted to pre-onset windows.
    scores=roll(v,w);streak=0;fa=False
    for i,q in enumerate(scores):
     if i+w-1>=onset:break
     streak=streak+1 if q>th else 0
     if streak>=persistence:fa=True;break
    rows.append(dict(seed=seed,severity=sev,window=w,threshold=th,detected=idx is not None,
      detection_index=idx,delay=None if idx is None else max(0,idx-(onset-w+1)),false_alarm=fa,
      mean_rpm=float(np.mean([q[2] for q in te]))))
 summary=[]
 for w in (1,5,10,20):
  for sev in (.75,.5,.25):
   q=[r for r in rows if r["window"]==w and r["severity"]==sev];d=[r["delay"] for r in q if r["detected"]]
   summary.append(dict(window=w,severity=sev,runs=len(q),detections=len(d),misses=len(q)-len(d),
     mean_delay=None if not d else float(np.mean(d)),false_alarm_runs=sum(r["false_alarm"] for r in q),
     mean_rpm=float(np.mean([r["mean_rpm"] for r in q]))))
 result=dict(experiment="windowed_residual_detector_calibration",seeds=seeds,summary=summary,per_run=rows,
  limitations=["Synthetic simulator only; no physical airflow or hardware evidence.",
  "Rolling windows overlap and are statistically dependent.",
  "Thresholding is a baseline, not validated fault diagnosis."])
 p=Path(out);p.mkdir(parents=True,exist_ok=True)
 (p/"windowed_residual_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
 lines=["# Windowed residual detector calibration","","| Window | Effectiveness | Detected | Missed | Mean delay | False alarms |","|---:|---:|---:|---:|---:|---:|"]
 for q in summary:lines.append(f'| {q["window"]} | {q["severity"]} | {q["detections"]}/{q["runs"]} | {q["misses"]} | {q["mean_delay"]} | {q["false_alarm_runs"]} |')
 (p/"windowed_residual_report.md").write_text("\n".join(lines)+"\n")
 return result
if __name__=="__main__":
 a=argparse.ArgumentParser();a.add_argument("--seeds",nargs="+",type=int,default=[2026,2027,2028,2029,2030]);a.add_argument("--training-runs",type=int,default=12);a.add_argument("--training-steps",type=int,default=250);a.add_argument("--test-steps",type=int,default=350);a.add_argument("--onset",type=int,default=150);a.add_argument("--out",default="data/experiments/stage14_windowed_residual");v=a.parse_args()
 print(json.dumps(study(v.seeds,v.training_runs,v.training_steps,v.test_steps,v.onset,out=v.out)["summary"],indent=2))
