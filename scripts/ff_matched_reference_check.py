"""Reference-vs-Plain-FF check and pre-registered tolerance bands for SECURE-FF-MATCHED-v1 (PLAINTEXT only).

For every seed:
  1. runs the existing Plain FF baseline (src/baselines/ff.py `run`, Benchmark v1: threshold 2.0) and the
     independent float64 reference (scripts/reference/ff_matched_reference.py) with the SAME negative-offset
     stream and compares loss per layer-epoch, validation correct counts, selected epoch and test count;
  2. runs R replicates of the fixed-point-aware EMULATOR (independent numpy negatives = the same uniform
     {1..9} law as the MPC sampler, unbiased stochastic rounding of the SGD step on the 2^-16 grid) and records
     the distribution of every quantity the MPC run opens.  From it the acceptance bands used by
     scripts/verify/verify_secure_ff_matched.py are derived BEFORE any official MPC run:
         band = mean +- max(5 * sd, relative/absolute floor)
     (floors: weighted loss 2 %, validation/test correct counts 15).  The bands only detect gross failures;
     they are never widened after an official run.
Nothing here is MPC evidence.

Usage: ~/venvs/mp-spdz-ml/bin/python scripts/ff_matched_reference_check.py --seeds 42 --replicates 20 --out-dir DIR
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_matched_reference as R  # noqa: E402

FINAL_BATCH = 8
LOSS_REL_FLOOR = 0.02
COUNT_FLOOR = 15


def units(loss_weighted_sum):
    """The MPC's opened quantity: sum_b loss_b * (B_b / FINAL_BATCH) = sum_b loss_b * len(b) / 8."""
    return loss_weighted_sum / FINAL_BATCH


def compare_with_plain(seed, data):
    from baselines import ff
    train_ds, test_ds, tr, va, te = ff.get_data()
    t0 = time.time()
    history, summary = ff.run(train_ds, test_ds, tr, va, te, seed, 1, threshold=2.0)
    t_plain = time.time() - t0
    t0 = time.time()
    ref = R.run_reference(seed, data, "full", "baseline", "float")
    t_ref = time.time() - t0
    rows, max_loss_dev, max_val_dev = [], 0.0, 0
    for h, r in zip(history, ref["history"]):
        dev = abs(h["local_loss"] - r["local_loss"])
        max_loss_dev = max(max_loss_dev, dev)
        plain_val = None if h["validation_accuracy_all_layers_pct"] is None else round(
            h["validation_accuracy_all_layers_pct"] * 10)
        if plain_val is not None:
            max_val_dev = max(max_val_dev, abs(plain_val - r["val_correct"]))
        rows.append({"layer": r["layer"], "epoch": r["epoch"], "plain_local_loss": h["local_loss"],
                     "reference_local_loss": r["local_loss"], "abs_loss_deviation": dev,
                     "plain_val_correct": plain_val, "reference_val_correct": r["val_correct"]})
    plain_test = round(summary["final_test_all_layers_pct"] * 10)
    return {"seed": seed, "rows": rows, "max_abs_loss_deviation": max_loss_dev,
            "max_val_correct_deviation": max_val_dev,
            "plain": {"selected_layer2_epoch": summary["selected_layer2_epoch"],
                      "selected_inference_variant": summary["selected_inference_variant"],
                      "best_validation_correct": round(summary["best_validation_accuracy_pct"] * 10),
                      "test_correct_all_layers": plain_test,
                      "trainable_parameters": summary["trainable_parameters"],
                      "seconds": t_plain},
            "reference": {"best_epoch": ref["best_epoch"], "best_val_correct": ref["best_val_correct"],
                          "test_correct": ref["test_correct"], "seconds": t_ref},
            "agree": {"selected_epoch": summary["selected_layer2_epoch"] == ref["best_epoch"],
                      "best_val": round(summary["best_validation_accuracy_pct"] * 10) == ref["best_val_correct"],
                      "test": plain_test == ref["test_correct"],
                      "loss_within_1e-4": max_loss_dev < 1e-4,
                      "val_counts_within_2": max_val_dev <= 2}}


def stats(values):
    sd = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"mean": statistics.fmean(values), "sd": sd, "min": min(values), "max": max(values)}


def bands(seed, data, replicates):
    cols = {}
    for k in range(replicates):
        em = R.run_reference(seed, data, "full", "independent", "stochastic", emulator_seed=1000 * seed + k)
        for h in em["history"]:
            cols.setdefault(f"train_L{h['layer']}E{h['epoch']}", []).append(units(h["loss_weighted_sum"]))
            if h["val_correct"] is not None:
                cols.setdefault(f"val_E{h['epoch']}", []).append(h["val_correct"])
        cols.setdefault("best_epoch", []).append(em["best_epoch"])
        cols.setdefault("best_val_correct", []).append(em["best_val_correct"])
        cols.setdefault("test_correct", []).append(em["test_correct"])
    out = {}
    for key, values in cols.items():
        s = stats(values)
        if key.startswith("train_"):
            tol = max(5 * s["sd"], LOSS_REL_FLOOR * abs(s["mean"]))
        elif key == "best_epoch":
            tol = None
        else:
            tol = max(5 * s["sd"], COUNT_FLOOR)
        s["tolerance"] = tol
        s["band"] = None if tol is None else [s["mean"] - tol, s["mean"] + tol]
        s["values"] = values
        out[key] = s
    return {"seed": seed, "replicates": replicates, "units": "weighted_loss = sum_b loss_b * B_b / 8",
            "rule": f"mean +- max(5 sd, floor); floors: loss {LOSS_REL_FLOOR:.0%}, counts {COUNT_FLOOR}",
            "kind": "PLAINTEXT fixed-point-aware emulator (stochastic update rounding); not MPC",
            "quantities": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--replicates", type=int, default=20)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"refusing to reuse {args.out_dir}")
    args.out_dir.mkdir(parents=True)
    data = R.make_data("full")
    for seed in args.seeds:
        cmp = compare_with_plain(seed, data)
        (args.out_dir / f"plain_ff_vs_reference_seed{seed}.json").write_text(json.dumps(cmp, indent=2) + "\n")
        print(f"seed {seed}: max|dloss|={cmp['max_abs_loss_deviation']:.2e} agree={cmp['agree']}")
        if args.replicates:
            b = bands(seed, data, args.replicates)
            (args.out_dir / f"tolerance_bands_seed{seed}.json").write_text(json.dumps(b, indent=2) + "\n")
            print(f"seed {seed}: bands from {args.replicates} emulator replicates written")


if __name__ == "__main__":
    main()
