"""5-seed plaintext accuracy of the exact PARITY-v2 procedures (float64 reference; NOT MPC).

FF variants via scripts/reference/parity_v2_reference.run_ff (same selection rule as ff_v2.mpc), seeds 42-46,
baseline negative stream.  BP is in results/fairness/bp_lr_sweep (src/baselines/bp.py, same split and rule).
Refuses to overwrite its output.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_matched_reference as R  # noqa: E402
import parity_v2_reference as P  # noqa: E402

OUT = ROOT / "results/fairness/v2_plaintext_accuracy.json"
VARIANTS = ("B", "B_C2", "B_C3", "B_C2_C3")          # C1 is the same function as B


def main():
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    data = R.make_data("full")
    res = {}
    for v in VARIANTS:
        rows = []
        for seed in (42, 43, 44, 45, 46):
            r = P.run_ff(v, seed, data, "full")
            rows.append(dict(seed=seed, best_epoch=r["best_epoch"], val=r["best_val_correct"] / 10,
                             test=r["test_correct"] / 10))
            print(v, rows[-1], flush=True)
        t = [x["test"] for x in rows]
        res[v] = dict(runs=rows, test_mean=statistics.mean(t), test_sd=statistics.stdev(t))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    for v, r in res.items():
        print(f"{v:10s} test {r['test_mean']:.1f} +- {r['test_sd']:.1f}  " + " / ".join(f"{x['test']:.1f}" for x in r["runs"]))


if __name__ == "__main__":
    main()
