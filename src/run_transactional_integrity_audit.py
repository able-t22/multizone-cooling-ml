"""Audit transactional RLS commit/rollback invariants under controlled outcomes.

This is a software-integrity experiment using synthetic regression data, not
thermal hardware or controller-safety validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from online_rls import MultiOutputRLS
from transactional_rls import TransactionalRLS


def _estimator(seed: int) -> tuple[MultiOutputRLS, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(80, 4))
    w = rng.normal(size=(4, 3))
    y = x @ w + rng.normal(0, 0.03, size=(80, 3))
    model = MultiOutputRLS(4, 3, forgetting_factor=0.995, delta=100.0)
    model.fit(x, y)
    return model, rng.normal(size=(1, 4)), rng.normal(size=(1, 3))


def _same_state(a, b) -> bool:
    return (
        a.samples_seen == b.samples_seen
        and np.array_equal(a.coefficients, b.coefficients)
        and np.array_equal(a.covariance, b.covariance)
    )


def run_integrity_audit(*, seeds=None, output_dir="data/experiments/transactional_integrity"):
    seeds = [2026, 2027, 2028] if seeds is None else list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    records = []
    for seed in seeds:
        # Accepted candidate must change the live state and increment samples.
        model, x, y = _estimator(seed)
        before = model.get_state()
        accepted = TransactionalRLS(model).update(x, y, validator=lambda _: True)
        after = model.get_state()
        records.append({"seed": seed, "case": "accepted", "accepted": accepted.accepted,
                        "state_unchanged": _same_state(before, after),
                        "samples_delta": after.samples_seen - before.samples_seen,
                        "reason": accepted.reason})

        # Validator rejection must leave every live state field untouched.
        model, x, y = _estimator(seed)
        before = model.get_state()
        rejected = TransactionalRLS(model).update(x, y, validator=lambda _: False)
        after = model.get_state()
        records.append({"seed": seed, "case": "validator_rejection", "accepted": rejected.accepted,
                        "state_unchanged": _same_state(before, after),
                        "samples_delta": after.samples_seen - before.samples_seen,
                        "reason": rejected.reason})

        # Numerical failure in the isolated candidate must not leak into live state.
        model, _, _ = _estimator(seed)
        before = model.get_state()
        failed = TransactionalRLS(model).update(
            np.full((1, 4), 1e308), np.ones((1, 3)), validator=lambda _: True
        )
        after = model.get_state()
        records.append({"seed": seed, "case": "numerical_failure", "accepted": failed.accepted,
                        "state_unchanged": _same_state(before, after),
                        "samples_delta": after.samples_seen - before.samples_seen,
                        "reason": failed.reason})

        # A validator exception propagates, but candidate state remains isolated.
        model, x, y = _estimator(seed)
        before = model.get_state()
        raised = False
        def broken_validator(_):
            raise RuntimeError("intentional validator failure")
        try:
            TransactionalRLS(model).update(x, y, validator=broken_validator)
        except RuntimeError:
            raised = True
        after = model.get_state()
        records.append({"seed": seed, "case": "validator_exception", "accepted": False,
                        "state_unchanged": _same_state(before, after),
                        "samples_delta": after.samples_seen - before.samples_seen,
                        "reason": "exception_propagated" if raised else "exception_not_raised"})

    cases = sorted({r["case"] for r in records})
    summary = []
    for case in cases:
        group = [r for r in records if r["case"] == case]
        summary.append({
            "case": case,
            "trials": len(group),
            "accepted": sum(bool(r["accepted"]) for r in group),
            "state_unchanged_trials": sum(bool(r["state_unchanged"]) for r in group),
            "expected_state_unchanged_trials": len(group) if case != "accepted" else 0,
            "all_invariants_pass": all(
                (not r["state_unchanged"] and r["samples_delta"] == 1)
                if case == "accepted"
                else (r["state_unchanged"] and r["samples_delta"] == 0)
                for r in group
            ) and (case != "validator_exception" or all(r["reason"] == "exception_propagated" for r in group))
        })
    report = {
        "experiment": "transactional_rls_integrity_audit",
        "seeds": seeds,
        "cases": summary,
        "all_invariants_pass": all(s["all_invariants_pass"] for s in summary),
        "per_trial": records,
        "limitations": [
            "Synthetic regression and software-state integrity only; not thermal hardware validation.",
            "Does not establish that any particular validator is an adequate accuracy or thermal-safety criterion.",
            "Validator exceptions are intentionally propagated; callers must handle them.",
            "No concurrent-thread or process-level mutation is exercised."
        ]
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "transactional_integrity_metrics.json").write_text(json.dumps(report, indent=2) + "\\n")
    lines = [
        "# Transactional RLS integrity audit", "",
        "| Case | Trials | Accepted | State unchanged | Invariants pass |",
        "|---|---:|---:|---:|---:|"
    ]
    for item in summary:
        lines.append(f'| {item["case"]} | {item["trials"]} | {item["accepted"]} | {item["state_unchanged_trials"]} | {item["all_invariants_pass"]} |')
    lines += ["", f'**Overall invariants pass:** {report["all_invariants_pass"]}', "", "## Limitations"]
    lines += ["- " + item for item in report["limitations"]]
    (out / "transactional_integrity_report.md").write_text("\\n".join(lines) + "\\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--out", default="data/experiments/transactional_integrity")
    args = parser.parse_args()
    result = run_integrity_audit(seeds=args.seeds, output_dir=args.out)
    print(json.dumps({"summary": result["cases"], "all_invariants_pass": result["all_invariants_pass"]}, indent=2))
    if not result["all_invariants_pass"]:
        raise SystemExit("transactional integrity invariant failed")


if __name__ == "__main__":
    main()
