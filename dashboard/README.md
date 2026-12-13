# Multi-Zone Cooling Research Studio

Streamlit analytics and interactive simulation dashboard for the 3-zone / 3-fan thermal research project.

## Run on Windows

From the repository root:

\`\`\`powershell
git checkout feature/streamlit-research-dashboard
py dashboard/install_and_run.py
\`\`\`

The installer creates an isolated Python environment, extracts the dashboard, installs Streamlit/Plotly plus the scikit-learn/joblib versions used by the serialized model, applies the Live Model-in-the-Loop workspace, and starts Streamlit.

Open the local URL printed in the terminal (normally http://localhost:8501).

Install [GitHub CLI](https://cli.github.com/) and authenticate once with \`gh auth login\`. The installer downloads the latest successful research outputs, including the separately audited noise-aware model from the \`research/model-generalization-evaluation\` branch.

## Workspaces

- **Live Simulation Lab**: interactive simulator controls, animated replay, fan RPM/PWM, workload and thermal maps.
- **Live Model-in-the-Loop**: calls the saved trained predictor at each step, forecasts the next filtered temperature state and compares it with the independently advanced simulator.
- **Thermal Explorer, Scenario Lab, Fan Coupling, Model Diagnostics, Seed Sweep, Online Adaptation, Closed-Loop MPC, N−1 Safety, Dataset & Reports**: interactive Plotly views of recorded experiment artifacts.

## Model quality and overfitting evidence

The current audited model is \`ridge_alpha_0.1\`, trained to predict the next-step change in a **causal 7-sample trailing moving-average temperature signal**. It was evaluated across five simulator seeds, 250 independent runs and 123,000 post-filter samples. Run groups were isolated: 200 runs for training/model selection and 50 untouched runs for final testing. Model selection used four-fold GroupKFold on training runs only.

Held-out synthetic-simulator results:

| Metric | Result |
|---|---:|
| Train-fold MAE | 0.02084 °C/step |
| Cross-validation MAE | 0.02085 °C/step |
| Held-out test MAE | 0.02074 °C/step |
| Held-out test RMSE | 0.02692 °C/step |
| Held-out R² | 0.7624 |
| Train/validation relative gap | 0.024% |
| Improvement over filtered persistence baseline | 53.7% lower MAE |
| Tolerance score within ±0.05 °C/step | 94.25% |

The tolerance score is not generic classification accuracy. It means 94.25% of held-out zone-step forecasts were within ±0.05 °C/step of the next filtered-sensor target. The audit found no material overfitting: training, cross-validation and held-out errors are very close.

**Important target distinction:** this model forecasts the moving-average sensor trend, not the raw instantaneous sensor reading. Its MAE must not be compared directly with raw one-step MAE as if the targets were identical. A seven-sample moving average suppresses sensor noise, but it also delays and attenuates sudden transients. Retain hard safety thresholds and fan-failure interlocks on raw sensor readings; never rely on the smoothed model alone for safety.

Read the complete audit report and plots in the GitHub Actions artifact produced by the Model Generalization Audit workflow.

## How the live model page works

The Live Model-in-the-Loop page uses the same seven-sample trailing filter and next-step workload alignment as the audited model. It predicts a change in the filtered signal before the simulator advances, then scores the forecast against the next filtered sensor state. It also shows raw sensor readings and latent simulator temperature separately for visual context.

The dashboard may show a brief warm-up period before forecasts start because the model requires seven sensor samples to construct its trailing input window.

## Scope and limitations

All results are synthetic simulation evidence, not physical hardware measurements or a safety certification. The live workspace is an on-demand open-loop prediction experiment, not a hardware connection or an MPC actuator. Before hardware use, validate sensor calibration, workload timing, fan-RPM feedback, model drift and raw-sensor safety interlocks on an instrumented prototype.
