# Improved measured model artifacts

The Streamlit dashboard reads its improved-model scorecard from
`real_world_thermal/improved_model_metrics.json`.

To enable forecast inference locally, copy the two released model files from the
**improved measured-data model and evidence package** into this directory:

- `bmc60_blended_final_model.joblib`
- `aau_extratrees_final_model.joblib`

The paths must be:

```
real_world_thermal/model_release/bmc60_blended_final_model.joblib
real_world_thermal/model_release/aau_extratrees_final_model.joblib
```

Then run:

```bash
streamlit run dashboard/app.py
```

In **Measured-data lab**, choose the BMC ~60-second or AAU next-observation task,
upload the corresponding processed transition CSV from the real-world pipeline,
and select **Run released model**. Raw upstream CSV files are not valid inference
inputs: the released estimators expect the pipeline's run/time fields and prepared
history/interval features. The prediction table can be exported as CSV.

BMC errors are in processed source units because the upstream CSV export omits the
original OpenBMC sensor scale/unit metadata. AAU errors are in °C. The benchmarks
remain separate tasks and are not evidence of enclosure-level fan-control,
active-probing, fan-fault, or N−1 validation.
