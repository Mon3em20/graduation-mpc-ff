"""Plaintext BP learning-rate sweep under the SAME protocol the FF step size was chosen with.

Fairness check (2026-12-07): the FF step size was raised 0.01 -> 0.03 after a plaintext sweep
(validation selection, 5 seeds, 5,000/1,000/1,000 split).  BP kept its untuned 0.05.  This script
gives BP the same treatment: identical data split, model, batch, epochs, seeds and checkpoint rule
as src/baselines/bp.py; only the module-level LR is varied.  Selection uses validation only;
test is reported once per run at the validation-selected epoch.  Never overwrites: refuses an
existing output file.
"""
import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.baselines import bp  # noqa: E402

LRS = (0.05, 0.1, 0.2, 0.3, 0.5)
OUT = ROOT / "results" / "fairness" / "bp_lr_sweep" / "bp_lr_sweep.csv"


def main():
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    train, test, tr, va, te = bp.datasets_and_indices()
    rows = []
    for lr in LRS:
        bp.LR = lr
        for seed in bp.SEEDS:
            epochs, summary = bp.run(train, test, tr, va, te, seed, 0)
            rows.append(dict(lr=lr, seed=seed, selected_epoch=summary["selected_epoch"],
                             best_val=summary["best_validation_accuracy_pct"],
                             test=summary["final_test_accuracy_pct"],
                             val_per_epoch=" ".join(f"{e['validation_accuracy_pct']:.1f}" for e in epochs),
                             final_train_loss=epochs[-1]["train_loss"]))
            print(rows[-1], flush=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nlr    val mean±sd   test mean±sd   per-seed test")
    for lr in LRS:
        r = [x for x in rows if x["lr"] == lr]
        v = [x["best_val"] for x in r]
        t = [x["test"] for x in r]
        print(f"{lr:<5} {statistics.mean(v):5.1f}±{statistics.stdev(v):.1f}   "
              f"{statistics.mean(t):5.1f}±{statistics.stdev(t):.1f}   " + " / ".join(f"{x:.1f}" for x in t))


if __name__ == "__main__":
    main()
