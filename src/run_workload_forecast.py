"""Run-wise recursive workload forecast baselines."""
import argparse,json,os
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,mean_squared_error
from sklearn.preprocessing import StandardScaler
from generate_dataset import generate_run
from run_research_evaluation import split_run_ids
LAGS=(1,2,4,8);HORIZONS=(1,3,5,10)
def build_frame(runs,steps,seed):
 if runs<12 or steps<=18: raise ValueError("insufficient runs or steps")
 rows=[]
 for rid in range(runs): rows.extend(generate_run(rid,seed+rid,steps))
 f=pd.DataFrame(rows).sort_values(["run_id","timestamp"]).reset_index(drop=True);g=f.groupby("run_id",sort=False)
 cols=[f"workload_zone_{i}" for i in range(1,4)]
 for lag in LAGS:
  for c in cols:f[f"{c}_lag{lag}"]=g[c].shift(lag)
 for c in cols:f[f"{c}_target"]=g[c].shift(-1)
 return f.dropna().reset_index(drop=True)
def run_study(runs=50,steps=500,seeds=(2026,2027,2028),out="data/experiments/workload_forecast"):
 if len(seeds)<2 or len(set(seeds))!=len(seeds):raise ValueError("need two unique seeds")
 allseed=[]
 for seed in seeds:
  f=build_frame(runs,steps,seed);tr,cal,te=split_run_ids(f.run_id.unique(),seed+17)
  train=f[f.run_id.isin(tr)];test=f[f.run_id.isin(te)]
  features=[f"workload_zone_{i}_lag{l}" for l in LAGS for i in range(1,4)];targets=[f"workload_zone_{i}_target" for i in range(1,4)]
  scaler=StandardScaler().fit(train[features]);model=Ridge(alpha=1.0).fit(scaler.transform(train[features]),train[targets])
  acc={m:{h:{"y":[],"p":[]} for h in HORIZONS} for m in ("persistence","ridge_recursive")}
  for _,run in test.groupby("run_id",sort=True):
   v=run[[f"workload_zone_{i}" for i in range(1,4)]].to_numpy(float)
   for start in range(max(LAGS),len(v)-max(HORIZONS)-1,5):
    hist=v[start-max(LAGS):start+1].copy();rp=hist.copy()
    for h in range(1,max(HORIZONS)+1):
     x=np.concatenate([rp[-l] for l in LAGS]).reshape(1,-1)
     rp=np.vstack([rp,model.predict(scaler.transform(x))[0]])
     if h in HORIZONS:
      for name,pred in (("persistence",hist[-1]),("ridge_recursive",rp[-1])):
       acc[name][h]["y"].append(v[start+h]);acc[name][h]["p"].append(pred)
  packed={}
  for name in acc:
   packed[name]={}
   for h in HORIZONS:
    y=np.vstack(acc[name][h]["y"]);p=np.vstack(acc[name][h]["p"])
    packed[name][str(h)]={"samples":len(y),"mae":float(mean_absolute_error(y,p)),"rmse":float(mean_squared_error(y,p)**.5)}
  allseed.append({"seed":seed,"train_run_ids":tr,"calibration_run_ids_reserved":cal,"test_run_ids":te,"metrics":packed})
 summary={}
 for name in ("persistence","ridge_recursive"):
  summary[name]={}
  for h in HORIZONS:
   vals=[s["metrics"][name][str(h)] for s in allseed]
   summary[name][str(h)]={"mae_mean":float(np.mean([x["mae"] for x in vals])),"mae_sd":float(np.std([x["mae"] for x in vals])),"rmse_mean":float(np.mean([x["rmse"] for x in vals])),"rmse_sd":float(np.std([x["rmse"] for x in vals]))}
 result={"experiment":{"name":"recursive_workload_forecast_baselines","seeds":list(seeds),"runs_per_seed":runs,"steps_per_run":steps,"lags":list(LAGS),"horizons":list(HORIZONS),"split":"independent run IDs; calibration partition reserved","models":"persistence vs Ridge recursive autoregression; scaler fit on training runs only","simulator_only":True,"code_revision":os.environ.get("GITHUB_SHA","not_recorded")},"summary":summary,"per_seed":allseed,"limitations":["Synthetic simulator workload only; no real server telemetry.","Simulator-specific workload temporal structure may not transfer to production.","Calibration runs reserved but unused; point forecasts only.","Recursive model errors compound across horizons."]}
 d=Path(out);d.mkdir(parents=True,exist_ok=True);(d/"workload_forecast_metrics.json").write_text(json.dumps(result,indent=2))
 lines=["# Recursive workload forecast baselines","","Synthetic simulator evidence only.","","| Model | Horizon | MAE | RMSE |","|---|---:|---:|---:|"]
 for n in summary:
  for h in HORIZONS:
   m=summary[n][str(h)];lines.append(f"| {n} | {h} | {m['mae_mean']:.6f} | {m['rmse_mean']:.6f} |")
 lines+=["","## Limitations"]+[f"- {x}" for x in result["limitations"]];(d/"workload_forecast_report.md").write_text("\n".join(lines)+"\n")
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument("--runs",type=int,default=50);p.add_argument("--steps",type=int,default=500);p.add_argument("--seeds",type=int,nargs="+",default=[2026,2027,2028]);p.add_argument("--out",default="data/experiments/workload_forecast");a=p.parse_args();print(json.dumps(run_study(a.runs,a.steps,tuple(a.seeds),a.out)["summary"],indent=2))
if __name__=="__main__":main()
