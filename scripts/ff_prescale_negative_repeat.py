"""Repeat the secure negative-label generator many times and summarise the offset distribution.

Distributional sanity of secure_offsets() under real 3-party MPC: every run draws 9,000 secret
offsets (labels = i mod 10, public synthetic pattern) and opens only the in-MPC histogram of
offsets 1..9 (diag mode).  Needs the schedule compiled once (run_ff_prescale.sh ... negative diag
9000); this script then executes it N times with Scripts/ring.sh and `-IF <inputs>/Input`.

Usage: MP_SPDZ_ROOT=... python scripts/ff_prescale_negative_repeat.py --inputs DIR --runs 100 --out FILE
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CRIT_P05, CRIT_P01, CRIT_P001 = 15.507, 20.090, 26.124     # chi-square, 8 dof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    mp = Path(os.environ["MP_SPDZ_ROOT"])
    schedule = "ff_prescale-negative-diag-9000"
    if not (mp / "Programs" / "Schedules" / f"{schedule}.sch").exists():
        sys.exit(f"compile first: {schedule}")
    env = {k: v for k, v in os.environ.items() if k != "DEBUG"}
    hists, chis = [], []
    for _ in range(args.runs):
        r = subprocess.run(["Scripts/ring.sh", schedule, "-IF", str(args.inputs.resolve() / "Input")],
                           cwd=mp, capture_output=True, text=True, env=env)
        m = re.search(r"^G\.hist=(\[.*\])$", r.stdout, re.M)
        if r.returncode != 0 or not m:
            sys.exit(f"run failed: {r.stderr[-500:]}")
        h = json.loads(m.group(1))
        e = sum(h) / 9
        hists.append(h)
        chis.append(sum((c - e) ** 2 / e for c in h))
    pooled = [sum(h[k] for h in hists) for k in range(9)]
    e = sum(pooled) / 9
    summary = {
        "experiment_id": "SECURE-FF-PRESCALE-v1", "runs": args.runs, "labels_per_run": 9000,
        "histograms": hists, "chi_square_per_run": chis,
        "mean_chi_square_expected_8": sum(chis) / len(chis), "max_chi_square": max(chis),
        "runs_above_p0.05": sum(c > CRIT_P05 for c in chis),
        "runs_above_p0.01": sum(c > CRIT_P01 for c in chis),
        "runs_above_p0.001": sum(c > CRIT_P001 for c in chis),
        "pooled_counts": pooled, "pooled_samples": sum(pooled),
        "pooled_chi_square_8dof": sum((c - e) ** 2 / e for c in pooled),
        "pooled_critical_p0.001": CRIT_P001,
    }
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "histograms"}, indent=1))


if __name__ == "__main__":
    main()
