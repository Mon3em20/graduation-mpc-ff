#!/usr/bin/env python3
"""Aggregate FF-OPBENCH-v2 result directories (reads logs only).  usage: ffob_summarize.py OUT.json DIR [DIR ...]
Later directories override earlier ones for the same group (used for the goodness_dots re-run)."""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffob_parse_log as P

def collect(d):
    runs = {}
    for f in sorted(Path(d, "logs").glob("*.log")):
        if f.name.startswith("selftest"):
            continue
        g, rest = f.name.rsplit(".rep", 1)[0].rsplit("_", 1)[0], f.name.rsplit("_", 1)[1]
        mode = rest.split(".")[0]
        runs.setdefault(g, {}).setdefault(mode, []).append(P.parse_run(f.read_text()))
    return runs

def med(xs): return statistics.median(xs) if xs else None

def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    expected = json.loads(Path("mpc/programs/ff/opbench_v2/ffob_selftest_expected.json").read_text())
    allruns, st = {}, {}
    for d in dirs:
        for g, m in collect(d).items():
            allruns[g] = m
        s = Path(d, "logs/selftest.rep1.log")
        if s.exists():
            r = P.parse_run(s.read_text()); st[d] = P.check_selftest(r["selftest"], expected)
    res = {}
    for g, m in sorted(allruns.items()):
        ops, nulls = m.get("op", []), m.get("null", [])
        row = {"reps": len(ops)}
        t = [r["timer1"] for r in ops if "timer1" in r]
        row["seconds_median"] = med([x["seconds"] for x in t])
        row["seconds_min_max"] = [min(x["seconds"] for x in t), max(x["seconds"] for x in t)] if t else None
        row["party0_mb_timer_median"] = med([x["mb"] for x in t])
        row["rounds_median"] = med([x["rounds"] for x in t])
        gd = [o["global_mb"] - n["global_mb"] for o, n in zip(ops, nulls) if "global_mb" in o and "global_mb" in n]
        row["global_mb_diff_median"] = med(gd)
        san = [all(ok for ok, _ in P.check_sanity(r["check"], expected, g)) for r in ops if "check" in r]
        row["sanity_pass"] = f"{sum(san)}/{len(san)}"
        res[g] = row
    Path(out).write_text(json.dumps({"groups": res, "selftest": {d: [all(ok for ok, _ in v), len(v)] for d, v in st.items()}}, indent=1))
    for g, r in res.items():
        print(f"{g:28s} t={r['seconds_median']:.3f}s  p0={r['party0_mb_timer_median']:.3f}MB  glob={r['global_mb_diff_median']}  rounds={r['rounds_median']}  sanity={r['sanity_pass']}")
    print(json.dumps({d: [all(ok for ok, _ in v), len(v)] for d, v in st.items()}))
main()
