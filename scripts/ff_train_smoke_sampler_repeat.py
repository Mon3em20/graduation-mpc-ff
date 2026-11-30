"""Repeat `ff_train_smoke.mpc sampler dist 9000` N times under real 3-party MPC and summarise the
offset histograms (chi-square per run, pooled).  Needs the schedule compiled once
(scripts/run_ff_train_smoke.sh <inputs> <out> sampler dist 9000).

Usage: MP_SPDZ_ROOT=... python scripts/ff_train_smoke_sampler_repeat.py --inputs DIR --runs 200 --out FILE.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CRIT = {"0.05": 15.507, "0.01": 20.090, "0.001": 26.124}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    mp = Path(os.environ["MP_SPDZ_ROOT"])
    schedule = "ff_train_smoke-sampler-dist-9000"
    if not (mp / "Programs" / "Schedules" / f"{schedule}.sch").exists():
        sys.exit(f"compile first: {schedule}")
    env = {k: v for k, v in os.environ.items() if k != "DEBUG"}
    hists, chis, fails = [], [], 0
    for _ in range(args.runs):
        r = subprocess.run(["Scripts/ring.sh", schedule, "-IF", str(args.inputs.resolve() / "Input")],
                           cwd=mp, capture_output=True, text=True, env=env)
        m = re.search(r"^S\.hist=(\[.*\])$", r.stdout, re.M)
        f = re.search(r"^S\.failures=(\d+)$", r.stdout, re.M)
        if r.returncode != 0 or not m:
            sys.exit(f"run failed: {r.stderr[-400:]}")
        h = json.loads(m.group(1))
        e = sum(h) / 9
        hists.append(h)
        chis.append(sum((c - e) ** 2 / e for c in h))
        fails += int(f.group(1))
    pooled = [sum(h[k] for h in hists) for k in range(9)]
    e = sum(pooled) / 9
    summary = {"experiment_id": "SECURE-FF-TRAIN-SMOKE-v1", "runs": args.runs, "labels_per_run": 9000,
               "histograms": hists, "chi_square_per_run": chis,
               "mean_chi_square_expected_8": sum(chis) / len(chis), "max_chi_square": max(chis),
               **{f"runs_above_p{p}": sum(c > v for c in chis) for p, v in CRIT.items()},
               "pooled_counts": pooled, "pooled_samples": sum(pooled),
               "pooled_chi_square_8dof": sum((c - e) ** 2 / e for c in pooled), "pooled_critical_p0.001": CRIT["0.001"],
               "total_failures": fails}
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("histograms",)}, indent=1))


if __name__ == "__main__":
    main()
