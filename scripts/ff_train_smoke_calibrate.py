"""Calibrate the ulp tolerances of verify_ff_train_smoke.py from independent real MPC executions.

Takes run directories written by ff_train_smoke_experiment.py with --reps N (every S1..S4 scenario
was executed N times); verifies EACH repetition on its own and reports the worst error per class:
  G goodness vs emulator, U softplus/sigmoid vs emulator, L loss vs emulator,
  R max |W (or b) update error| vs the emulator expectation of the step.
Rule: tolerance = max(4, ceil(2 x worst)) ulp.   Writes calibration_summary.json.

Usage: python scripts/ff_train_smoke_calibrate.py --runs <run-dir>... --fixtures DIR --out FILE
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
import verify_ff_train_smoke as V  # noqa: E402


def classify(test_id):
    parts = test_id.split(":")
    if parts[0] in ("C03",):
        return "G"
    if parts[0] == "C04":
        return "U"
    if parts[0] == "C05":
        return "L"
    if parts[0] == "C06" and parts[-1] == "W_update_vs_rounding_model" or parts[0] == "C07":
        return "R"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    scen, batch = V.load_fixtures(args.fixtures)
    worst, per_sample, n = {}, [], 0
    for run in args.runs:
        for name in ("S1_init_L12", "S2_late_L1", "S3_early_L2", "S4_late_L2"):
            for rep in sorted((run / f"{name}_reps").glob("rep_*.log")):
                with tempfile.TemporaryDirectory() as tmp:
                    d = Path(tmp) / name
                    d.mkdir()
                    shutil.copy(rep, d / "run_stdout.log")
                    r = V.Report()
                    V.verify_scenario(r, name, Path(tmp), args.fixtures, scen, batch)
                for row in r.rows:
                    cls = classify(row["test_id"])
                    if cls and row["max_ulp_error"] is not None:
                        worst[cls] = max(worst.get(cls, 0.0), row["max_ulp_error"])
                        per_sample.append({"run": run.name, "scenario": name, "rep": rep.name,
                                           "test": row["test_id"], "ulp": row["max_ulp_error"]})
                n += 1
    tol = {c: max(4, math.ceil(2 * w)) for c, w in worst.items()}
    summary = {"executions_verified": n, "worst_ulp": worst, "tolerance_ulps": tol,
               "rule": "max(4, ceil(2 x worst))"}
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
