"""Stage 15 final multi-seed evaluation orchestrator (simulation-only)."""
from __future__ import annotations
import argparse, json, platform, subprocess, sys
from pathlib import Path
import numpy as np
from run_research_evaluation import run_benchmark as run_model_benchmark
from run_closed_loop_evaluation import run_closed_loop_evaluation as run_closed_loop

def _git_revision():
    """Return the exact checked-out Git commit, or an explicit fallback."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    revision = result.stdout.strip()
    return revision or "unavailable"

def _flatten_numeric(value, prefix=""):
    flattened = {}
    if isinstance(value, dict):
        for key, child in value.items():
            # Experiment configuration is metadata, not a model-performance metric.
            if not prefix and key == "experiment":
                continue
            name = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten_numeric(child, name))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
        flattened[prefix] = float(value)
    return flattened

def _numeric_summary(rows):
    flattened = [_flatten_numeric(row) for row in rows]
    keys = sorted({key for row in flattened for key in row})
    summary = {}
    for key in keys:
        values = [row[key] for row in flattened if key in row]
        summary[key] = {"mean": float(np.mean(values)), "population_std": float(np.std(values)), "min": float(np.min(values)), "max": float(np.max(values)), "n": len(values)}
    return summary
def run_final_evaluation(seeds=None, runs=50, steps=500, closed_loop_steps=150, out="data/experiments/stage15_final"):
    seeds = [2026,2027,2028,2029,2030] if seeds is None else list(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds): raise ValueError("at least two unique seeds are required")
    if runs < 20 or steps < 50 or closed_loop_steps < 20: raise ValueError("runs>=20, steps>=50 and closed_loop_steps>=20 required")
    root = Path(out); root.mkdir(parents=True, exist_ok=True)
    model_rows=[]; control_rows=[]; seed_outputs=[]
    for seed in seeds:
        seed_dir=root / f"seed_{seed}"; seed_dir.mkdir(parents=True, exist_ok=True)
        model = run_model_benchmark(runs=runs, steps=steps, seed=seed, output_dir=str(seed_dir / "model_benchmark"))
        control = run_closed_loop(seeds=[seed], training_runs=max(20,runs//2), training_steps=steps, simulation_steps=closed_loop_steps, output_dir=str(seed_dir / "closed_loop"))
        model_rows.append(model); control_rows.append(control)
        seed_outputs.append({"seed":seed,"model_benchmark_path":str(seed_dir/"model_benchmark"),"closed_loop_path":str(seed_dir/"closed_loop")})
    git_revision = _git_revision()
    metrics={"experiment":{"name":"stage15_final_multiseed_evaluation","git_revision":git_revision,"seeds":seeds,"runs_per_seed":runs,"steps_per_run":steps,"closed_loop_steps":closed_loop_steps,"evidence_type":"synthetic_simulation_only","python_version":sys.version,"platform":platform.platform()},"model_benchmark_per_seed":model_rows,"model_benchmark_numeric_summary":_numeric_summary(model_rows),"closed_loop_per_seed":control_rows,"closed_loop_numeric_summary":_numeric_summary([row.get("scenario_summary", {}) for row in control_rows]),"seed_outputs":seed_outputs,"limitations":["Synthetic simulator only; no measured thermal plant, airflow, or hardware validation.","Seeds quantify simulator stochasticity, not real-world population uncertainty.","Closed-loop MPC depends on assumed future workload and heuristic uncertainty margins.","Temperature thresholds are experiment settings, not hardware safety limits.","No hardware-in-the-loop, sensor calibration, actuator characterization, or independent engineering safety review."]}
    (root/"final_evaluation_metrics.json").write_text(json.dumps(metrics,indent=2,default=str)+"\n")
    lines=["# Stage 15 — Final evaluation and ablations","",f"- Git revision: {git_revision}",f"- Seeds: {seeds}",f"- Model benchmark: {runs} runs × {steps} steps per seed",f"- Closed-loop simulation: {closed_loop_steps} steps per seed","- Evidence class: synthetic simulation only","","## Model benchmark summary","","| Metric | Mean | Population SD | N |","|---|---:|---:|---:|"]
    for name,v in metrics["model_benchmark_numeric_summary"].items(): lines.append("| {} | {:.6g} | {:.6g} | {} |".format(name,v["mean"],v["population_std"],v["n"]))
    lines += ["","## Closed-loop policy summary","","| Metric | Mean | Population SD | N |","|---|---:|---:|---:|"]
    for name,v in metrics["closed_loop_numeric_summary"].items(): lines.append("| {} | {:.6g} | {:.6g} | {} |".format(name,v["mean"],v["population_std"],v["n"]))
    lines += ["","## Per-seed outputs","","| Seed | Model benchmark | Closed-loop |","|---:|---|---|"]
    for row in seed_outputs: lines.append("| {} | `{}` | `{}` |".format(row["seed"],row["model_benchmark_path"],row["closed_loop_path"]))
    lines += ["","## Limitations",""] + ["- "+x for x in metrics["limitations"]]
    (root/"final_evaluation_report.md").write_text("\n".join(lines)+"\n")
    manifest={"command":"python src/run_final_evaluation.py","git_revision":git_revision,"seeds":seeds,"runs":runs,"steps":steps,"closed_loop_steps":closed_loop_steps,"artifacts":["final_evaluation_metrics.json","final_evaluation_report.md","experiment_manifest.json"],"seed_outputs":seed_outputs,"evidence_type":"synthetic_simulation_only"}
    (root/"experiment_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--seeds",nargs="+",type=int,default=[2026,2027,2028,2029,2030]); p.add_argument("--runs",type=int,default=50); p.add_argument("--steps",type=int,default=500); p.add_argument("--closed-loop-steps",type=int,default=150); p.add_argument("--out",default="data/experiments/stage15_final"); a=p.parse_args()
    result=run_final_evaluation(a.seeds,a.runs,a.steps,a.closed_loop_steps,a.out)
    print(json.dumps({"seeds":result["experiment"]["seeds"],"model_summary_metric_count":len(result["model_benchmark_numeric_summary"]),"closed_loop_seed_runs":len(result["closed_loop_per_seed"]),"limitations":result["limitations"]},indent=2))

if __name__=="__main__": main()