# Multi-Zone Cooling Research Studio

Streamlit analytics and interactive simulation dashboard for the 3-zone / 3-fan thermal research project.

## Run on Windows

From the repository root:

```powershell
git checkout feature/streamlit-research-dashboard
py dashboard/install_and_run.py
```

The installer creates an isolated Python environment, extracts the dashboard, installs Streamlit/Plotly plus the scikit-learn/joblib versions compatible with the saved Ridge model, applies the Live Model-in-the-Loop workspace, and starts Streamlit.

Open the local URL printed in the terminal (normally http://localhost:8501).

## Workspaces

- **Live Simulation Lab**: interactive simulator controls, animated replay, fan RPM/PWM, workload and thermal maps.
- **Live Model-in-the-Loop**: loads the actual `thermal_ridge.joblib` trained by the Nightly Research Validation workflow (or reproduces the repository's StandardScaler + Ridge training on the prepared clean dataset if the model file is unavailable).
- **Thermal Explorer, Scenario Lab, Fan Coupling, Model Diagnostics, Seed Sweep, Online Adaptation, Closed-Loop MPC, N−1 Safety, Dataset & Reports**: multiple interactive Plotly visualisations of the recorded experiment artifacts.

## Enabling predictions from your trained model

The Live Model-in-the-Loop page searches for:

1. `dashboard_data/core/models/thermal_ridge.joblib`
2. The prepared `dashboard_data/core/data/processed/clean_dataset.csv` (used for fallback retraining when the serialized model is missing).

To download the latest successful research artifacts automatically, install [GitHub CLI](https://cli.github.com/) and authenticate once:

```powershell
gh auth login
```

The setup script attempts to run `Download_Research_Data.ps1` when neither the trained model nor clean dataset is present. You can also execute that script manually from the extracted dashboard folder. If you skip the download and no clean dataset is present, the plant-only Live Simulation Lab still works, but model predictions cannot be shown until the trained model or dataset is available.

## How model predictions are calculated

At simulation step *t*, the fitted Ridge model receives the same 13 inputs used by the repository training script: three zone temperatures, three current fan RPM values, three lagged fan RPM values, three zone workloads and ambient temperature. It predicts the temperature change for the next step. The simulator then advances independently, and the forecast is compared with its next true state. MAE, RMSE and per-zone residual charts are calculated from those aligned forecasts. Fan failures, workload changes and fan command profiles can be injected interactively.

This is genuine inference from the repository's trained predictor, but the validation plant is still synthetic. It is a one-step-ahead open-loop experiment, not MPC actuation, live hardware telemetry, or a safety certification.

## Visualisations

The dashboard uses line and area charts, grouped bars, scatter and parity plots, histograms, heatmaps, 3D trajectories, parallel coordinates, error curves and controller comparisons. It is not limited to box plots.

All simulation results remain synthetic until the model and plant are validated against instrumented hardware.
