#!/usr/bin/env python3
"""Offline parser/evaluator for FF-OPBENCH-v2 logs.  Reads text logs only; never launches anything.

A run log (stdout+stderr of party 0) contains lines such as (formats taken from the recorded SECURE-FF-MATCHED-v1 logs):
    Stopped timer 1 at 0.2247 (10.16 MB, 1341 rounds, 0.2117 CPU seconds, 0.1498 communication seconds)
    Time1 = 0.449974 seconds (20.2694 MB, 2680 rounds, 0.425601 CPU seconds, 0.304072 communication seconds)
    Data sent = 35.0012 MB in ~14344 rounds (party 0 only; use '-v' for more details)
    Global data sent = 121.934 MB (all parties)
    FFOB.check group=G mode=op n=32768 sum=... sumsq=...
    FFOB.st name=relu values v0 v1 ...

parse_run(text) -> dict;  cost(op_run, null_run) -> attributable cost;  check_sanity / check_selftest -> list of (ok, message).
"""
import json
import re
import sys
from pathlib import Path

NUM = r"([-+0-9.eE]+)"
TIMER = re.compile(r"Time1 = " + NUM + r" seconds \(" + NUM + r" MB, (\d+) rounds, " + NUM + r" CPU seconds, " + NUM + r" communication seconds\)")
TOTAL_TIME = re.compile(r"^Time = " + NUM + r" seconds", re.M)
DATA = re.compile(r"Data sent = " + NUM + r" MB in ~(\d+) rounds")
GLOBAL = re.compile(r"Global data sent = " + NUM + r" MB")
CHECK = re.compile(r"FFOB\.check group=(\S+) mode=(\S+) n=(\d+) sum=" + NUM + r" sumsq=" + NUM)
ST = re.compile(r"^FFOB\.st name=(\S+) values(.*)$", re.M)


def parse_run(text):
    r = {}
    m = TIMER.search(text)
    if m:
        r["timer1"] = dict(seconds=float(m[1]), mb=float(m[2]), rounds=int(m[3]), cpu_seconds=float(m[4]), comm_seconds=float(m[5]))
    m = TOTAL_TIME.search(text)
    if m:
        r["total_seconds"] = float(m[1])
    m = DATA.search(text)
    if m:
        r["party0_mb"], r["party0_rounds"] = float(m[1]), int(m[2])
    m = GLOBAL.search(text)
    if m:
        r["global_mb"] = float(m[1])
    m = CHECK.search(text)
    if m:
        r["check"] = dict(group=m[1], mode=m[2], n=int(m[3]), sum=float(m[4]), sumsq=float(m[5]))
    r["selftest"] = {m[1]: [float(x) for x in m[2].split()] for m in ST.finditer(text)}
    return r


def cost(op, null):
    """Attributable cost of the operator = op run minus null run (global, party-0 total) and the op run's own timer 1 (party 0)."""
    out = {}
    if "timer1" in op:
        out["timer_party0"] = dict(op["timer1"])
    for key, label in (("party0_mb", "party0_mb_diff"), ("global_mb", "global_mb_diff")):
        if key in op and key in null:
            out[label] = op[key] - null[key]
    if "party0_rounds" in op and "party0_rounds" in null:
        out["party0_rounds_diff"] = op["party0_rounds"] - null["party0_rounds"]
    if "timer1" in op and "party0_mb_diff" in out:
        out["timer_vs_total_diff_mb"] = op["timer1"]["mb"] - out["party0_mb_diff"]     # consistency of two attributions
    return out


def check_sanity(chk, expected, group):
    """Plausibility of the synthetic result (non-degenerate, right magnitude) -- NOT a correctness proof."""
    info = expected["groups"][group]
    key = info["sanity_key"]
    if key is None:     # composite forward passes: magnitude not derived analytically -> non-degenerate and finite only
        msq = chk["sumsq"] / chk["n"]
        return [(0 < msq < 1e9, f"{group}: result non-degenerate (mean square {msq:.6g}); magnitude not analytically bounded")]
    q = expected["sanity"]["mean_square"][key]
    lo, hi = expected["sanity"]["band"]
    msq = chk["sumsq"] / chk["n"]
    res = [(lo * q <= msq <= hi * q, f"{group}: mean square {msq:.6g} within [{lo * q:.6g}, {hi * q:.6g}]")]
    if key in ("onehot_pos", "neg_onehot_public_shift"):
        res.append((abs(chk["sum"] - 128) < 1e-6, f"{group}: exactly one 1 per label (sum {chk['sum']} == 128)"))
    if key == "cmp_gt0":
        res.append((abs(chk["sum"] - chk["n"] / 2) < 6 * (chk["n"] ** 0.5) / 2, f"{group}: balanced bits (sum {chk['sum']})"))
    return res


def check_selftest(sts, expected):
    res = []
    for name, e in expected["selftest"].items():
        got = sts.get(name)
        if got is None or len(got) != len(e["values"]):
            res.append((False, f"selftest {name}: missing or wrong length"))
            continue
        err = max(abs(a - b) for a, b in zip(got, e["values"]))
        res.append((err <= e["tol"] + 1e-12, f"selftest {name}: max |err| {err:.3g} (tol {e['tol']:.3g})"))
    return res


if __name__ == "__main__":
    # usage: ffob_parse_log.py EXPECTED_JSON LOG [LOG ...]    (prints a JSON summary; reads files only)
    expected = json.loads(Path(sys.argv[1]).read_text())
    for p in sys.argv[2:]:
        run = parse_run(Path(p).read_text())
        out = {"log": p, "run": {k: v for k, v in run.items() if k != "selftest"}}
        if run["selftest"]:
            out["selftest_checks"] = check_selftest(run["selftest"], expected)
        elif "check" in run and run["check"]["mode"] == "op":
            out["sanity_checks"] = check_sanity(run["check"], expected, run["check"]["group"])
        print(json.dumps(out, indent=1))
