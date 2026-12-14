# Automated Real-World Thermal ML Pipeline

This is a separate research pipeline. It does not replace or modify the synthetic simulator, Stage 15 evaluation, or existing Streamlit simulation dashboard.

## 1. BMC measured server telemetry (primary fan/thermal benchmark)

- Source: https://github.com/arealuser/bmcdata
- Upstream revision pinned in code: 24904fa9a9bac49a3f6f3198bb04e1be5e2707ea
- The upstream repository identifies measurements from a dual-socket Phytium S2500 server.
- Measurements include CPU/chipset temperatures, four fan RPM signals, inlet/outlet temperatures, PSU fan speed, PSU inlet temperature and PSU power.
- File-level experiment metadata describes fan mode, governor and workload.
- The importer understands the InfluxDB CSV export format, filters BMC rows and treats each source file as an independent run.
- The downloader uses the committed `bmc_file_manifest.json`, generated from the pinned upstream Git tree and containing all 124 CSV filenames, Git blob SHAs and byte sizes. Each download/cache hit is SHA- and size-verified against that manifest; no runtime GitHub Contents API listing is needed.
- The upstream README inventory is retained only for fan-mode/workload metadata. At the pinned source revision it contains two stale names and omits two files present in the actual `data/` tree; the mismatch is recorded in acquisition provenance.
- The upstream repository includes an MIT license; retain attribution and verify the upstream terms when redistributing derived data.

Important scope: CPU and chipset sensors are four measured server-component locations. They are not the same as three independent zones in the proposed enclosure. Results are labelled as a measured-server benchmark and must not be presented as validation of the patent's exact three-zone geometry.

**Sensor-unit normalisation:** the pinned upstream collector, `scripts/controller/fetchbmc.py`, reads OpenBMC `/xyz/openbmc_project/sensors/enumerate` and stores `round(Value * 10**Scale, 2)` in InfluxDB. The collector does not write the original per-sensor `Scale` value or `ReadingUnits` into the exported row, so exact scale reconstruction from the public CSV alone is impossible. The pipeline therefore applies auditable run-wise magnitude-based divisors (temperature, PSU power, voltage and current), preserves the original numeric export in `source_export_*` columns, and records the collector revision, collector-file hash and inferred divisors in `unit_normalization_json`. These inferred engineering-unit conversions must be confirmed against the original BMC sensor metadata before hardware engineering use. Fan mode remains categorical because fixed PWM values and PID temperature set-points are different quantities.

## 2. AAU measured server-room field dataset (separate facility-level benchmark)

- Source: https://zenodo.org/records/24831920
- DOI: https://doi.org/10.5281/zenodo.24831920
- The current Zenodo record is version v2. Its AAU archive contains 16 experiments across four airflow configurations and four IT-load levels. The v2 record notes that temperature data in some tests were corrected.
- Contains measured server inlet/outlet temperature, cooling supply/return temperature and IT/data-centre power. The archive also describes rack/room thermal and energy KPIs.
- It does not contain individual fan RPM inputs. It is therefore trained and evaluated as a separate inlet-temperature prediction task, never merged into the BMC fan-control benchmark.
- The downloader first attempts the Zenodo record API. If the API is temporarily unavailable, it uses the v2 landing-page archive checksum (MD5 `e5b90aaaee89edcc7c7382937e5ad66e`) and verifies the archive before extraction. Existing cached archives are also checksum-verified; invalid caches are downloaded again.
- The AAU archive uses the record's CC-BY-4.0 licence. Retain attribution when redistributing derived data.


## Intended enclosure telemetry hand-off

The public BMC/AAU datasets are not a substitute for measurements from the actual enclosure. A strict importer is provided for the canonical 3-zone/3-fan CSV schema:

    python -m real_world_thermal.enclosure_telemetry path/to/enclosure_telemetry.csv

The importer validates explicitly timezone-qualified timestamps, required sensor/actuator columns and physical field units, keeps independent `run_id` values separate, audits run duration/sampling cadence/channel variation, generates history-v2 features from past/current values only, and creates next-observation plus approximately 60-second temperature-delta targets. Naive timestamps are rejected rather than assumed to be UTC. It does not train a model or send actuator commands.

Run the dataset preflight before model training:

    python -m real_world_thermal.enclosure_readiness path/to/enclosure_telemetry.csv

The JSON/Markdown report checks the five-run requirement, within-run heat/fan-command excitation, RPM coverage, sampling-gap warnings and metadata presence. It does not certify sensor calibration, identify causal coupling, or prove physical N−1 recovery.

Use the [CSV template](../templates/three_zone_enclosure_telemetry_template.csv) and follow the [enclosure telemetry hand-off guide](../docs/enclosure_telemetry_handoff.md). The [physical validation protocol](../docs/physical_validation_protocol.md) defines calibration, coupling identification, shadow-mode probing and single-fan outage tests. A measured-enclosure model and physical N−1 claim remain blocked until those actual measurements are collected and independently reviewed.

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

## Paired feature ablation and operating-condition generalization

After the main ingestion/training pipeline, run:

    python -m real_world_thermal.feature_ablation --seeds 42 7 21 84 123

This performs a fixed Ridge(alpha=10) sensitivity study with paired, run-disjoint holdouts, comparing three feature sets: no history, history v1 (previous temperature deltas and prior sample interval), and history v2 (past/current per-second temperature and fan-RPM slopes plus two-observation deltas/slopes). It also performs leave-one-workload-family-out and leave-one-fan-controller-family-out tests where a category has at least five independent source runs.

The v2 features are backward-looking only. They do not use future temperature targets or the future target interval. Per-run diagnostics remain aligned after rows with incomplete targets are removed.

Outputs are saved under `real_world_thermal/outputs/feature_ablation/`:
- `summary.json`, `report.md`, `metrics.csv`, and `per_run_metrics.csv`.

This fixed-estimator study isolates feature sensitivity; it is not the grouped-CV champion model-selection result. It reports zero-change persistence on every split so a lower MAE than another ML model is not mistaken for a useful predictor.

The primary grouped-CV model-selection candidate set also includes `zero_change_persistence`. The selected pipeline can therefore be the zero-delta baseline when it outperforms every learned estimator on training-only grouped cross-validation. The baseline is not just reported after the model has already been selected.

## Multi-horizon forecast sensitivity

After the main pipeline and processed BMC CSV are available, run:

    python -m real_world_thermal.horizon_analysis --seeds 42 7 21 84 123

This evaluates 60-, 120-, 180- and 300-second temperature-delta targets using fixed Ridge(alpha=10), identical run-disjoint GroupShuffleSplit seeds, v2 telemetry features, and zero-change persistence. The target is the first measurement at or after the requested horizon, accepted through 30 seconds beyond that horizon. Targets are generated separately within each source run, preventing a future observation from another experiment being used as a label.

Outputs are saved under `real_world_thermal/outputs/horizon_analysis/`:
- `summary.json`, `report.md`, `metrics.csv`, and `per_run_metrics.csv`.

This is a sensitivity benchmark, not model selection, an autonomous control forecast, or physical safety validation.

## What training/evaluation does

- Creates next-observation temperature-change targets from actual recorded time-series.
- Also builds a separate approximately 60-second horizon using the first measured sample at or after 60 seconds (accepted actual horizon 60–90 seconds), allowing a more control-relevant comparison with the one-step task. The additional multi-horizon script evaluates 60, 120, 180 and 300 seconds independently within each run.
- Filters one-step BMC transitions to at most 60 seconds so unusually long telemetry gaps do not get treated as ordinary next-sample transitions.
- Keeps complete source files/runs disjoint between training and held-out testing.
- Uses GroupKFold only inside the training runs for model selection.
- Compares zero-change persistence, Ridge regularisation strengths, ExtraTrees, Random Forest and Histogram Gradient Boosting inside grouped cross-validation on training runs only.
- Benchmarks the repository's multi-output RLS implementation on BMC telemetry, including frozen and prequential (predict-before-update) results.
- Reports MAE, RMSE, R-squared and explicitly labelled tolerance rates (not classification accuracy).
- Compares against a zero-delta persistence baseline.
- Saves model bundles, held-out predictions, candidate comparison CSVs, JSON metrics, Markdown reports and 12 BMC diagnostic plots.

## Interpretation safeguards

- Do not mix synthetic and measured rows in the real-data benchmarks.
- Do not call the BMC component sensors three enclosure zones.
- Do not claim the public BMC dataset contains a controlled N-1 failure campaign unless such a campaign is independently verified.
- The target is the change to the next recorded sample. Sampling intervals vary, so metrics are expressed per recorded transition and interval statistics are reported. Longer-horizon results use the first observation at or after the requested time, with a documented upper tolerance.
- The AAU benchmark is separate because its schema lacks individual fan RPM.
- Good held-out scores on these sources do not prove transfer to another server/enclosure, physical control safety, or patent performance.
- Any cross-source transfer experiment must define common sensors and targets first and keep source/system identity disjoint across testing.

## Reproducibility and citations

The BMC source commit is pinned in the Python module. The AAU record is identified by its Zenodo record/DOI; the output provenance records retrieved record metadata. Retain the report and provenance with any graphs used in an academic submission. The hardware-dependent commissioning, thermal-coupling, probing and N−1 test sequence is specified in [the physical validation protocol](../docs/physical_validation_protocol.md).

Suggested citations:

1. BMC dataset repository: https://github.com/arealuser/bmcdata (MIT-licensed repository; cite the associated TEAP/HyperFan work identified in its README when writing a paper).
2. Melgaard et al., AAU server-room field data: https://doi.org/10.5281/zenodo.24831920.
