from __future__ import annotations

import base64
import os
from pathlib import Path
import subprocess
import sys
import venv
import zipfile

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "dashboard_source_bundle.zip.b64"
BUNDLE_PARTS = sorted(HERE.glob("dashboard_source_bundle.part*"))
APP_DIR = HERE / "app"
VENV_DIR = APP_DIR / ".venv"


def python_in_venv() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def install_source() -> None:
    app_file = APP_DIR / "streamlit_app.py"
    if app_file.exists():
        print(f"Dashboard source already extracted: {APP_DIR}")
        return
    if BUNDLE.exists():
        encoded = BUNDLE.read_text(encoding="ascii").strip()
    elif BUNDLE_PARTS:
        encoded = "".join(part.read_text(encoding="ascii").strip() for part in BUNDLE_PARTS)
    else:
        raise FileNotFoundError(f"Source bundle parts are missing beside {__file__}")

    APP_DIR.mkdir(parents=True, exist_ok=True)
    archive_bytes = base64.b64decode(encoded, validate=True)
    archive_path = HERE / "dashboard_source_bundle.zip"
    archive_path.write_bytes(archive_bytes)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                target = (APP_DIR / member.filename).resolve()
                if APP_DIR.resolve() not in target.parents and target != APP_DIR.resolve():
                    raise RuntimeError(f"Unsafe archive path: {member.filename}")
            archive.extractall(APP_DIR)
    finally:
        archive_path.unlink(missing_ok=True)

    if not app_file.exists():
        raise RuntimeError("The source bundle was extracted but streamlit_app.py is missing.")
    print("Dashboard source extracted.")


def install_live_model_workspace() -> None:
    patcher = HERE / "apply_live_model_patch.py"
    module = HERE / "live_model_lab.py"
    if not patcher.is_file() or not module.is_file():
        raise FileNotFoundError("Live model workspace patch/module is missing from the dashboard folder.")
    subprocess.run(
        [sys.executable, str(patcher), str(APP_DIR), str(module)],
        check=True,
    )


def prepare_environment() -> Path:
    if not VENV_DIR.exists():
        print("Creating isolated Python environment...")
        venv.EnvBuilder(with_pip=True).create(VENV_DIR)
    py = python_in_venv()
    if not py.exists():
        raise RuntimeError(f"Virtual-environment Python was not found: {py}")
    print("Installing dashboard dependencies...")
    subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run(
        [str(py), "-m", "pip", "install", "-r", str(APP_DIR / "requirements.txt")],
        check=True,
    )
    # Match the serialization environment used for thermal_ridge.joblib.
    subprocess.run(
        [str(py), "-m", "pip", "install", "scikit-learn==1.10.0", "joblib>=1.3"],
        check=True,
    )
    return py


def try_download_research_data() -> None:
    model_file = APP_DIR / "dashboard_data" / "core" / "models" / "thermal_ridge.joblib"
    clean_file = APP_DIR / "dashboard_data" / "core" / "data" / "processed" / "clean_dataset.csv"
    if model_file.exists() or clean_file.exists():
        print("Trained model or prepared dataset is already present.")
        return
    script = APP_DIR / "Download_Research_Data.ps1"
    if os.name != "nt" or not script.exists():
        print("Historical artifact download skipped. Live model inference needs the saved model or prepared clean dataset.")
        return
    print("Downloading the latest successful GitHub Actions research artifacts...")
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        cwd=APP_DIR, check=False,
    )
    if result.returncode != 0:
        print("Artifact download did not complete. Plant-only simulation remains available; model inference needs model/data files.")


def try_download_model_audit() -> None:
    model_file = APP_DIR / "dashboard_data" / "model_audit" / "thermal_filtered_best.joblib"
    if model_file.exists():
        print("Audited noise-aware model is already present.")
        return
    script = HERE / "Download_Model_Audit.ps1"
    if os.name != "nt" or not script.exists():
        print("Model-audit download skipped. The original saved-model path remains available.")
        return
    print("Downloading the latest successful five-seed generalization audit...")
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        cwd=APP_DIR, check=False,
    )
    if result.returncode != 0:
        print("The audited model was not downloaded; check GitHub CLI authentication and the audit workflow.")


def main() -> None:
    install_source()
    install_live_model_workspace()
    py = prepare_environment()
    try_download_research_data()
    try_download_model_audit()
    print("Launching Multi-Zone Cooling Research Studio at http://localhost:8501")
    subprocess.run(
        [str(py), "-m", "streamlit", "run", "streamlit_app.py"],
        cwd=APP_DIR, check=False,
    )


if __name__ == "__main__":
    main()
