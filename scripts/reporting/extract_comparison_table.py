#!/usr/bin/env python3
"""READ-ONLY extraction of the Secure BP / Secure FF seed-42 headline numbers from the ORIGINAL run logs into one CSV (+ JSON on stdout).
Nothing is estimated: a value that is not in a log is written as NOT_RECORDED.  usage: extract_comparison_table.py <out.csv>"""
import csv, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
FF = ROOT / "results/mpc/ff"
RUNS = {
    "Original FF (LR 0.01, secret L2 norm)": FF / "matched/SECURE-FF-MATCHED-v1/seed42_run_20261122_212319",
    "Higher-LR FF (LR 0.03, secret L2 norm)": FF / "codesign/SECURE-FF-CODESIGN-v1/seed42_A_full_20261201_130643",
    "Public-Scaling FF (LR 0.03, public scale)": FF / "codesign/SECURE-FF-CODESIGN-v1/seed42_B_full_20261201_131445",
}
BP = Path.home() / "secure-bp-runs/SECURE-BP-MATCHED-MATRIX-v1_full_seed42_run_20261115_234946/full.log"
NR = "NOT_RECORDED"


def common(t):
    return dict(
        mpspdz_time_s=float(re.search(r"^Time = ([\d.]+) seconds", t, re.M).group(1)),
        party0_mb=float(re.search(r"Data sent = ([\d.]+) MB in ~(\d+) rounds", t).group(1)),
        rounds=int(re.search(r"Data sent = ([\d.]+) MB in ~(\d+) rounds", t).group(2)),
        global_mb=float(re.search(r"Global data sent = ([\d.]+) MB", t).group(1)))


rows = []
for name, d in RUNS.items():
    t = (d / "run_stdout.log").read_text()
    vals = [int(x) for x in re.findall(r"^FFM\.val epoch=\d correct=(\d+)", t, re.M)]
    best = re.search(r"^FFM\.best epoch=(\d+) val_correct=(\d+)", t, re.M)
    test = int(re.search(r"^FFM\.test correct=(\d+)", t, re.M).group(1))
    rss = [int(x) for x in (d / "rss_kb.txt").read_text().split()]
    ct = re.search(r"compile_wall_seconds=([\d.]+) compile_peak_rss_kb=(\d+)", (d / "compile_time.txt").read_text())
    r = dict(experiment=name, family="Secure FF", architecture="784-128-128 (2 local ReLU layers, no output layer)", params=116992,
             validation_correct=int(best.group(2)), validation_acc_pct=int(best.group(2)) / 10, test_correct=test, test_acc_pct=test / 10,
             checkpoint=f"layer-2 epoch {best.group(1)} of 5 (validation-selected)", val_per_epoch=" ".join(map(str, vals)),
             learning_rate="0.01" if "0.01" in name else "0.03 (layer-2 weights 0.015 folded)" if "public" in name else "0.03",
             updates=400, presentations=100000, compile_flags="-M -E ring",
             wall_s=float(re.search(r"([\d.]+)", (d / "run_time.txt").read_text()).group(1)),
             compile_s=float(ct.group(1)), compile_peak_rss_mib=round(int(ct.group(2)) / 1024, 1),
             peak_rss_per_party_mib="/".join(f"{x / 1024:.1f}" for x in rss), source=str(d.relative_to(ROOT)), **common(t))
    rows.append(r)
t = BP.read_text()
v = re.search(r"^validation loss=([\d.]+) correct=(\d+)", t, re.M); te = re.search(r"^test loss=([\d.]+) correct=(\d+)", t, re.M)
wall = re.search(r"Elapsed \(wall clock\) time.*?: (\d+):([\d.]+)", t); rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", t)
rows.insert(0, dict(experiment="Secure BP (LR 0.05)", family="Secure BP", architecture="784-128-128-10 (output layer, softmax/CE)", params=118282,
                    validation_correct=int(v.group(2)), validation_acc_pct=int(v.group(2)) / 10, test_correct=int(te.group(2)), test_acc_pct=int(te.group(2)) / 10,
                    checkpoint="epoch 5 (fixed, no validation selection)", val_per_epoch="NOT_APPLICABLE", learning_rate="0.05", updates=200, presentations=25000,
                    compile_flags="-l -M -E ring (compile-run.py)", wall_s=int(wall.group(1)) * 60 + float(wall.group(2)), compile_s=NR, compile_peak_rss_mib=NR,
                    peak_rss_per_party_mib=f"max over wrapper children {int(rss.group(1)) / 1024:.1f}", source=str(BP), **common(t)))
cols = list(rows[0].keys())
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(json.dumps(rows, indent=1))
