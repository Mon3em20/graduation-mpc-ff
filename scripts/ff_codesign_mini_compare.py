"""Compare verified mini-run outputs of A and B (and the historical M0 mini run) with the pre-registered emulator bands. Reads only.
usage: ff_codesign_mini_compare.py OUT.json A_RUN B_RUN M0_RUN BANDS_DIR"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "verify"))
import verify_secure_ff_matched as V
out, runs, bdir = sys.argv[1], dict(zip(("A", "B", "M0"), sys.argv[2:5])), Path(sys.argv[5])
res = {}
for v, d in runs.items():
    d = Path(d)
    log = V.parse_log((d / "run_stdout.log").read_text())
    row = {"run": str(d), "train": {f"L{l}E{e}": x for l, e, x in log["train"]}, "val": [c for _, c, _ in log["val"]],
           "best": log["best"], "test": log["test"], "failures": log["failures"],
           "mp_spdz_time_s": log["time"], "party0_mb": log["party0_mb"], "party0_rounds": log["party0_rounds"], "global_mb": log["global_mb"]}
    rt = d / "run_time.txt"
    row["wall_s"] = float(re.search(r"run_wall_seconds=([\d.]+)", rt.read_text()).group(1)) if rt.exists() else None
    rss = d / "rss_kb.txt"
    row["peak_rss_mb"] = sorted(round(int(x) / 1024) for x in rss.read_text().split()) if rss.exists() else None
    if v != "M0":
        q = json.loads((bdir / f"tolerance_bands_{v}_mini_seed42.json").read_text())["quantities"]
        z = {}
        for k, val in row["train"].items():
            s = q[f"train_{k}"]; z[f"train_{k}"] = [round(val, 4), round(s["mean"], 4), round(s["sd"], 4), round((val - s["mean"]) / s["sd"], 2) if s["sd"] else None]
        row["emulator_z"] = z
        # discrimination: is the run inside the OTHER variant's band?
        other = "B" if v == "A" else "A"
        qo = json.loads((bdir / f"tolerance_bands_{other}_mini_seed42.json").read_text())["quantities"]
        row["inside_other_variants_band"] = {k: qo[f"train_{k}"]["band"][0] <= val <= qo[f"train_{k}"]["band"][1] for k, val in row["train"].items()}
    res[v] = row
Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps({v: {k: r[k] for k in ("train", "val", "best", "test", "mp_spdz_time_s", "wall_s", "party0_mb", "party0_rounds", "global_mb", "peak_rss_mb")} for v, r in res.items()}, indent=1))
for v in ("A", "B"):
    print(v, res[v]["emulator_z"]); print(v, "inside other band:", res[v]["inside_other_variants_band"])
