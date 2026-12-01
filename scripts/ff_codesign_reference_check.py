"""Pre-registered tolerance bands for the co-design variants A and B (PLAINTEXT fixed-point-aware emulator; not MPC evidence).

For `--variants A B` and `--profile mini|full`: one deterministic float reference run (baseline negative stream) and R emulator
replicates (independent numpy negatives = the MPC sampler's law, unbiased stochastic rounding of every SGD step and of the
one-off W2*cfix(c) product, FOLDED parametrisation = what ff_codesign_fixednorm.mpc computes).  Bands, same rule as M0's:
    band = mean +- max(5 sd, floor);   floors: weighted loss 2 %, correct counts: 15 (full) / 1 (mini: integer resolution)
Written BEFORE the corresponding MPC run; never widened afterwards.

Usage: ~/venvs/mp-spdz-ml/bin/python scripts/ff_codesign_reference_check.py --profile mini --replicates 50 --out-dir NEW_DIR
"""
import argparse, json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_codesign_reference as C   # noqa: E402
import ff_matched_reference as R    # noqa: E402

FINAL_BATCH = {"full": 8, "mini": 4}
LOSS_REL_FLOOR = 0.02
COUNT_FLOOR = {"full": 15, "mini": 1}


def stats(v):
    sd = statistics.pstdev(v) if len(v) > 1 else 0.0
    return {"mean": statistics.fmean(v), "sd": sd, "min": min(v), "max": max(v)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["A", "B"])
    ap.add_argument("--profile", choices=["mini", "full"], required=True)
    ap.add_argument("--replicates", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out_dir.exists():
        raise SystemExit(f"refusing to reuse {a.out_dir}")
    a.out_dir.mkdir(parents=True)
    data = R.make_data(a.profile)
    fb = FINAL_BATCH[a.profile]
    for v in a.variants:
        ref = C.run_variant(v, a.seed, data, a.profile, "baseline", "float", representation="original")
        (a.out_dir / f"float_reference_{v}_{a.profile}_seed{a.seed}.json").write_text(json.dumps(
            {"variant": v, "kind": "float64 reference, baseline negative stream (not the MPC stream)",
             "history": [{k: h[k] for k in ("layer", "epoch", "loss_weighted_sum", "val_correct")} for h in ref["history"]],
             "best_epoch": ref["best_epoch"], "best_val_correct": ref["best_val_correct"], "test_correct": ref["test_correct"]}, indent=1))
        cols = {}
        for k in range(a.replicates):
            em = C.run_variant(v, a.seed, data, a.profile, "independent", "stochastic", emulator_seed=1000 * a.seed + k,
                               representation="folded")
            for h in em["history"]:
                cols.setdefault(f"train_L{h['layer']}E{h['epoch']}", []).append(h["loss_weighted_sum"] / fb)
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
                tol = max(5 * s["sd"], COUNT_FLOOR[a.profile])
            s["tolerance"], s["band"], s["values"] = tol, (None if tol is None else [s["mean"] - tol, s["mean"] + tol]), values
            out[key] = s
        (a.out_dir / f"tolerance_bands_{v}_{a.profile}_seed{a.seed}.json").write_text(json.dumps(
            {"variant": v, "profile": a.profile, "seed": a.seed, "replicates": a.replicates,
             "units": f"weighted_loss = sum_b loss_b * B_b / {fb}",
             "rule": f"mean +- max(5 sd, floor); floors: loss {LOSS_REL_FLOOR:.0%}, counts {COUNT_FLOOR[a.profile]}",
             "kind": "PLAINTEXT fixed-point-aware emulator (stochastic update rounding, folded parametrisation); not MPC",
             "quantities": out}, indent=1))
        print(v, a.profile, "bands written:", {k: [round(x, 3) for x in q["band"]] for k, q in out.items() if q["band"]} if a.profile == "mini" else "ok")


if __name__ == "__main__":
    main()
