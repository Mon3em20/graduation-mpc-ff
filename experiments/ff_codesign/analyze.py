"""Aggregate results/codesign/<group>/*.json into machine-readable CSV + printed tables (validation only)."""
import csv, glob, json, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "codesign"


def load(group):
    out = {}
    for f in sorted(glob.glob(str(RES / group / "*.json"))):
        r = json.load(open(f))
        out.setdefault(r["cfg"]["tag"], {})[r["cfg"]["seed"]] = r
    return out


def ms(v):
    v = list(v)
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, min(v), max(v))


def summarize(runs):
    rows = []
    for tag, seeds in runs.items():
        for s, r in seeds.items():
            E = r["epochs"]; n = r["cfg"]["epochs"]
            e1 = E[n - 1]                      # last epoch of layer 1
            last = E[-1]                       # last epoch of layer 2
            d1, d2 = e1["diag"][0], last["diag"][1]
            l2 = [e for e in E if e["layer"] == 2]
            rows.append(dict(
                tag=tag, seed=s, epochs=n, lr=r["cfg"]["lr"], opt=r["cfg"]["optimizer"], loss=r["cfg"]["loss"],
                alpha=r["cfg"]["alpha"], norm=r["cfg"]["norm"], neg=r["cfg"]["neg"],
                l1_val=e1["val_acc"]["layer1_only"],
                l2only_final=last["val_acc"]["layer2_only"], all_final=last["val_acc"]["all"],
                all_best=r["best"]["all"]["val_acc"], all_best_epoch=r["best"]["all"]["epoch"],
                l2only_best=max(e["val_acc"]["layer2_only"] for e in l2),
                l1_gap=d1["gap"], l1_pos_above=d1["pos_above_thr_pct"], l1_neg_below=d1["neg_below_thr_pct"],
                l1_pair_correct=d1["pair_correct_pct"], l2_gap=d2["gap"], l2_pair_correct=d2["pair_correct_pct"],
                l1_loss_final=e1["local_loss"], l2_loss_final=last["local_loss"],
                l1_inactive=d1["inactive_relu_pct"], l2_inactive=d2["inactive_relu_pct"],
                l1_dead=d1["dead_units_pct"], l2_dead=d2["dead_units_pct"],
                l1_wnorm=d1["weight_norm"], l2_wnorm=d2["weight_norm"],
                l2_init_pos=r["init_diag"]["2"]["pos_mean"] if "2" in r["init_diag"] else None,
                updates=r["total_updates"], presentations=r["total_presentations"], seconds=r["train_seconds"]))
    return rows


def table(rows, keys):
    by = {}
    for r in rows:
        by.setdefault(r["tag"], []).append(r)
    print(f"{'tag':30s} n " + " ".join(f"{k:>15s}" for k in keys))
    for tag, rr in by.items():
        cells = []
        for k in keys:
            m, sd, lo, hi = ms(x[k] for x in rr)
            cells.append(f"{m:7.2f}±{sd:5.2f}")
        print(f"{tag:30s} {len(rr)} " + " ".join(f"{c:>15s}" for c in cells))


KEYS = ["l1_val", "all_best", "all_final", "l2only_final", "l1_gap", "l2_gap", "l2_loss_final"]

if __name__ == "__main__":
    allrows = []
    for g in sys.argv[1:]:
        rows = summarize(load(g)); allrows += rows
        print("==", g)
        table(rows, KEYS)
    if allrows:
        tmp = RES / "summary_per_seed.new.csv"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
        tmp.replace(RES / "summary_per_seed.csv")
