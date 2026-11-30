"""Finalist report: per-seed validation/test, mean, SD, min/max and paired differences (seeds 42-46). Test is reported, never selected on."""
import glob, json, math, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "codesign"
SEEDS = (42, 43, 44, 45, 46)
T975_DF4 = 2.776           # two-sided 95 % t critical value, df = 4


def load(tag):
    out = {}
    for f in glob.glob(str(RES / "finalists" / f"{tag}_seed*.json")):
        r = json.load(open(f)); out[r["cfg"]["seed"]] = r
    return out


def vec(runs, key):
    return [key(runs[s]) for s in SEEDS]


VAL = {"all": lambda r: r["best"]["all"]["val_acc"],
       "layer1_only": lambda r: r["epochs"][r["cfg"]["epochs"] - 1]["val_acc"]["layer1_only"]}
TEST = {"all": lambda r: r["test_at_val_selected"]["all"], "layer1_only": lambda r: r["test_at_val_selected"]["layer1_only"]}


def stats(v):
    return dict(mean=st.mean(v), sd=st.stdev(v), min=min(v), max=max(v), per_seed=v)


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m, sd = st.mean(d), st.stdev(d)
    t = m / (sd / math.sqrt(len(d))) if sd > 0 else float("inf")
    return dict(mean_diff=m, sd_diff=sd, t=t, ci95=(m - T975_DF4 * sd / math.sqrt(5), m + T975_DF4 * sd / math.sqrt(5)),
                wins=sum(x > 0 for x in d), per_seed=d)


if __name__ == "__main__":
    tags = sorted({Path(f).name.rsplit("_seed", 1)[0] for f in glob.glob(str(RES / "finalists" / "*.json"))})
    runs = {t: load(t) for t in tags}
    runs = {t: r for t, r in runs.items() if len(r) == 5}
    report = {"seeds": SEEDS, "configs": {}, "paired": {}}
    print("| finalist | policy | val % mean ± sd | test % mean ± sd | test min–max | per-seed test |")
    print("|---|---|---:|---:|---:|---|")
    for t, r in runs.items():
        for pol in ("all", "layer1_only"):
            v, te = vec(r, VAL[pol]), vec(r, TEST[pol])
            report["configs"][f"{t}/{pol}"] = dict(val=stats(v), test=stats(te), updates=r[42]["total_updates"], presentations=r[42]["total_presentations"])
            print(f"| {t} | {pol} | {st.mean(v):.1f} ± {st.stdev(v):.1f} | {st.mean(te):.1f} ± {st.stdev(te):.1f} | {min(te):.1f}–{max(te):.1f} | {' / '.join(f'{x:.1f}' for x in te)} |")
    pairs = [("FIN1_tuned_thr_sgd0.05", "FIN0_baseline_sgd0.01"), ("FIN2_tuned_thr_sgd0.05_fixednorm", "FIN1_tuned_thr_sgd0.05"),
             ("FIN3_symba4_sgd0.01", "FIN1_tuned_thr_sgd0.05"), ("FIN4_symba4_sgd0.01_fixednorm", "FIN3_symba4_sgd0.01"),
             ("FIN5_baseline_sgd0.01_fixednorm", "FIN0_baseline_sgd0.01"), ("FIN7_tuned_thr_sgd0.05_fixednorm_e20", "FIN6_tuned_thr_sgd0.05_e20"),
             ("FIN9_adam0.001_fixednorm", "FIN8_adam0.001"), ("FIN6_tuned_thr_sgd0.05_e20", "FIN1_tuned_thr_sgd0.05"),
             ("FIN10_thr_sgd0.03", "FIN0_baseline_sgd0.01"), ("FIN11_thr_sgd0.03_fixednorm", "FIN10_thr_sgd0.03"),
             ("FIN13_thr_sgd0.03_fixednorm_e20", "FIN12_thr_sgd0.03_e20")]
    print("\n| paired comparison (A − B) | policy | split | mean diff pp | SD of diff | 95 % t-interval (df 4) | seeds A>B |")
    print("|---|---|---|---:|---:|---|---:|")
    for a, b in pairs:
        if a in runs and b in runs:
            for pol in ("all", "layer1_only"):
                for split, F in (("validation", VAL), ("test", TEST)):
                    p = paired(vec(runs[a], F[pol]), vec(runs[b], F[pol]))
                    report["paired"][f"{a} - {b} / {pol} / {split}"] = p
                    print(f"| {a} − {b} | {pol} | {split} | {p['mean_diff']:+.2f} | {p['sd_diff']:.2f} | [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] | {p['wins']}/5 |")
    out = RES / "finalists_report.json"
    if not out.exists():
        out.write_text(json.dumps(report, indent=1, default=list))
