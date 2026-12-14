# Automated Real-World Thermal ML Pipeline

This is a separate research pipeline. It does not replace or modify the synthetic simulator, Stage 15 evaluation, or existing Streamlit simulation dashboard.

## 1. BMC measured server telemetry (primary fan/thermal benchmark)

- Source: https://github.com/arealuser/bmcdata
- Upstream revision pinned in code: 24904fa9a9bac49a3f6f3198bb04e1be5e2707ea
- The upstream repository identifies measurements from a dual-socket Phytium S2500 server.
- Measurements include CPU/chipset temperatures, four fan RPM signals, inlet/outlet temperatures, PSU fan speed, PSU inlet temperature and PSU power.
- File-level experiment metadata describes fan mode, governor and workload.
- The importer understands the InfluxDB CSV export format, filters BMC rows and treats each source file as an independent run.
- The upstream repository includes an MIT license; retain attribution and verify the upstream terms when redistributing derived data.

Important scope: CPU and chipset sensors are four measured server-component locations. They are not the same as three independent zones in the proposed enclosure. Results are labelled as a measured-server benchmark and must not be presented as validation of the patent's exact three-zone geometry.

**Sensor-unit normalisation:** the upstream BMC collector formats Redfish values using `Value * 10**Scale`, but the exported CSV files do not retain the per-sensor Scale metadata. The files show run-level powers-of-ten differences for temperature and PSU channels. The pipeline therefore applies explicit magnitude-based divisors (temperature, PSU power, voltage and current), stores the divisors in each run's `unit_normalization_json`, and includes the choices in the metrics report. These inferred engineering-unit conversions require confirmation against the original BMC sensor metadata before hardware engineering use. Fan mode remains categorical because fixed PWM values and PID temperature set-points are different quantities.

## 2. AAU measured server-room field dataset (separate facility-level benchmark)

- Source: https://zenodo.org/records/24831920
- DOI: https://doi.org/10.5281/zenodo.24831920
- Contains measured server inlet/outlet temperature, cooling supply/return temperature and IT/data-centre power across configuration and IT-load experiments.
- It does not contain individual fan RPM inputs. It is therefore trained and evaluated as a separate inlet-temperature prediction task, never merged into the BMC fan-control benchmark.

## Run the whole pipeline

From the repository root, using Python 3.11 or newer (Python 3.13 is suitable):

    python -m pip install -r requirements-real-world.txt
    python -m real_world_thermal.pipeline --all

Outputs are written under real_world_thermal/outputs/ and local data under real_world_thermal/data/. Raw datasets are not committed to Git.

Useful variants:

    # Quick BMC smoke run using the first 12 upstream runs
    python -m real_world_thermal.pipeline --bmc-only --max-bmc-files 12
    # Full BMC benchmark
    python -m real_world_thermal.pipeline --bmc-only
    # Separate AAU field benchmark
    python -m real_world_thermal.pipeline --aau-only
    # Force source downloads again
    python -m real_world_thermal.pipeline --all --refresh

## What training/evaluation does

- Creates next-observation temperature-change targets from actual recorded time-series.
- Also builds a separate approximately 60-second horizon using the first measured sample at or after 60 seconds (accepted actual horizon 60–90 seconds), allowing a more control-relevant comparison with the one-step task.
- Filters one-step BMC transitions to at most 60 seconds so unusually long telemetry gaps do not get treated as ordinary next-sample transitions.
- Keeps complete source files/runs disjoint between training and held-out testing.
- Uses GroupKFold only inside the training runs for model selection.
- Compares Ridge regularisation strengths, ExtraTrees, Random Forest and Histogram Gradient Boosting.
- Benchmarks the repository's multi-output RLS implementation on BMC telemetry, including frozen and prequential (predict-before-update) results.
- Reports MAE, RMSE, R-squared and explicitly labelled tolerance rates (not classification accuracy).
- Compares against a zero-delta persistence baseline.
- Saves model bundles, held-out predictions, candidate comparison CSVs, JSON metrics, Markdown reports and 12 BMC diagnostic plots.

## Interpretation safeguards

- Do not mix synthetic and measured rows in the real-data benchmarks.
- Do not call the BMC component sensors three enclosure zones.
- Do not claim the public BMC dataset contains a controlled N-1 failure campaign unless such a campaign is independently verified.
- The target is the change to the next recorded sample. Sampling intervals vary, so metrics are expressed per recorded transition and interval statistics are reported.
- The AAU benchmark is separate because its schema lacks individual fan RPM.
- Good held-out scores on these sources do not prove transfer to another server/enclosure, physical control safety, or patent performance.
- Any cross-source transfer experiment must define common sensors and targets first and keep source/system identity disjoint across testing.

## Reproducibility and citations

The BMC source commit is pinned in the Python module. The AAU record is identified by its Zenodo record/DOI; the output provenance records retrieved record metadata. Retain the report and provenance with any graphs used in an academic submission.

Suggested citations:

1. BMC dataset repository: https://github.com/arealuser/bmcdata (MIT-licensed repository; cite the associated TEAP/HyperFan work identified in its README when writing a paper).
2. Melgaard et al., AAU server-room field data: https://doi.org/10.5281/zenodo.24831920.
