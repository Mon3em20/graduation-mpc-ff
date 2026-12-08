"""Depth control for the co-design result (2026-12-08).

FF-v2 C3 is a 1-layer FF (784-128, 100,480 params); the BP baseline is 784-128-128-10 (118,282).
Question a reviewer will ask: is a 1-hidden-layer BP (784-128-10, 101,770 params) cheaper and as
accurate?  This script runs plaintext BP-1L with EXACTLY the procedure of bp_lr_sweep.py
(src/baselines/bp.py: same split, batch, epochs, seeds, init RNG, validation-selected checkpoint,
test once) and the same lr grid; only make_model is replaced at run time (the frozen file is not
edited).  Never overwrites.
"""
import csv
import statistics
import sys
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.baselines import bp  # noqa: E402

LRS = (0.05, 0.1, 0.2, 0.3, 0.5)
OUT = ROOT / "results" / "fairness" / "bp_depth_control" / "bp_1hidden_lr_sweep.csv"


def make_model_1hidden():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def main():
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    bp.make_model = make_model_1hidden
    n_params = sum(p.numel() for p in make_model_1hidden().parameters())
    assert n_params == 101770, n_params
    train, test, tr, va, te = bp.datasets_and_indices()
    rows = []
    for lr in LRS:
        bp.LR = lr
        for seed in bp.SEEDS:
            epochs, summary = bp.run(train, test, tr, va, te, seed, 0)
            rows.append(dict(arch="784-128-10", params=n_params, lr=lr, seed=seed,
                             selected_epoch=summary["selected_epoch"],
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
