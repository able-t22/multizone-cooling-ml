# Multi-Zone Cooling Research Studio

A Streamlit dashboard for the 3-zone / 3-fan thermal simulation and research pipeline. Includes an interactive **Live Simulation Lab**, historical scenario analytics, model diagnostics, RLS adaptation, MPC comparisons, and N−1 / fan-probe safety analysis.

## Run from this branch

```powershell
git clone -b feature/streamlit-research-dashboard https://github.com/able-t22/multizone-cooling-ml.git
cd multizone-cooling-ml
py dashboard/install_and_run.py
```

The installer extracts the dashboard source bundle, creates an isolated `.venv`, installs Streamlit/Plotly dependencies, optionally downloads the latest successful research artifacts using GitHub CLI, and launches the dashboard. On Windows, install [GitHub CLI](https://cli.github.com/) and run `gh auth login` to enable automatic historical-artifact downloads. Without downloaded artifacts, the **Live Simulation Lab** is still usable.

## Live Simulation Lab

Run a new simulation from the browser without invoking simulator scripts in a terminal. Configure run length, seed, ambient temperature, fan PWM commands, zone workloads, fan failure, fan command profiles and workload profiles. Inspect animated zone temperatures, fan PWM/RPM response, fan power, workload trends, thermal heatmaps, coupling coefficients, 3D thermal state trajectories, and export the run to CSV.

## Research analytics

When the Actions artifacts are available, the remaining workspaces load recorded scenario, excitation, model-evaluation, multi-seed, online-adaptation, closed-loop MPC, and probe-safety outputs. The downloader discovers the latest successful Nightly Research Validation run instead of hardcoding an artifact ID.

**Modelling scope:** all results are synthetic simulator output. They are not real hardware measurements, validated airflow maps, measured watts, or a safety certification.
