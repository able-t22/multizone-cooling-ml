from __future__ import annotations

import shutil
import sys
from pathlib import Path

def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: apply_live_model_patch.py APP_DIRECTORY LIVE_MODEL_MODULE")
    app_dir = Path(sys.argv[1]).resolve()
    module = Path(sys.argv[2]).resolve()
    app_file = app_dir / "streamlit_app.py"
    if not app_file.is_file() or not module.is_file():
        raise FileNotFoundError("Dashboard app or live model module was not found.")
    shutil.copy2(module, app_dir / "live_model_lab.py")

    source = app_file.read_text(encoding="utf-8")
    if '"Live Model-in-the-Loop"' not in source:
        anchor = '            "Live Simulation Lab",'
        if anchor not in source:
            raise RuntimeError("Could not find the Workspace menu insertion point.")
        source = source.replace(
            anchor,
            anchor + '\n            "Live Model-in-the-Loop",',
            1,
        )

    branch = (
        '\nelif page == "Live Model-in-the-Loop":\n'
        '    from live_model_lab import render_live_model_lab\n'
        '    render_live_model_lab(APP_DIR, DATA_ROOT)\n'
    )
    if "render_live_model_lab(APP_DIR, DATA_ROOT)" not in source:
        footer = '\nst.divider()\nst.caption("Research Studio'
        if footer not in source:
            raise RuntimeError("Could not find the dashboard footer insertion point.")
        source = source.replace(footer, branch + footer, 1)

    app_file.write_text(source, encoding="utf-8")
    print("Live Model-in-the-Loop workspace installed.")


if __name__ == "__main__":
    main()
