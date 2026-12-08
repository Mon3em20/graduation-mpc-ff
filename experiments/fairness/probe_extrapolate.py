"""Extrapolate PARITY-v2 full-benchmark cost from two cost probes (ESTIMATE, not a measurement).

probe  = 2 x 128 + 8 training rows per trained layer-epoch, validation 2 chunks, test 1 chunk (FF chunk 50, BP 100)
probe2 = probe + one more full batch
  one full batch      = probe2.train - probe.train            (per trained layer; seconds, party-0 MB, rounds)
  final (8-row) batch = probe.train - 2 * one full batch
  one inference chunk = probe.validation - probe.test (FF); = probe.test (BP: both sets are one 100-row chunk)
Full benchmark (seed-42 schedule): per trained layer 5 epochs x (39 full + 1 final batch); FF: 5 validation sweeps of
20 chunks + 1 test sweep of 20; BP: 5 validation sweeps of 10 chunks + 1 test sweep of 10; 5 checkpoint copies.
Not included: loading the 2,000 validation/test records and the one-off W2 folding (outside the timers in both).
Usage: probe_extrapolate.py <probe_ts> <probe2_ts> [--out file.json]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "results/mpc/v2/probe"
KEYS = ("seconds", "mb", "rounds")


def ph(d, name):
    return json.loads((d / "measured.json").read_text())["phases"].get(name)


def sub(a, b, k=1.0):
    return {x: a[x] - k * b[x] for x in KEYS}


def lin(*terms):
    return {x: sum(c * t[x] for c, t in terms) for x in KEYS}


def estimate(p1, p2, program):
    out, total = {}, {x: 0.0 for x in KEYS}
    layers = [n for n in ("training_layer1_or_bp", "training_layer2") if ph(p1, n)]
    for n in layers:
        batch = sub(ph(p2, n), ph(p1, n))
        final = sub(ph(p1, n), batch, 2)
        epoch = lin((39, batch), (1, final))
        out[n] = dict(per_full_batch=batch, per_final_batch=final, full_run=lin((5, epoch)))
    # FF probe: validation = 2 chunks, test = 1 chunk; BP probe: validation = test = 1 chunk of 100
    chunk = ph(p1, "test") if program == "bp" else sub(ph(p1, "validation"), ph(p1, "test"))
    chunks = 10 if program == "bp" else 20
    out["inference_per_chunk"] = chunk
    out["validation_full_run"] = lin((5 * chunks, chunk))
    out["test_full_run"] = lin((chunks, chunk))
    out["checkpoint_full_run"] = lin((5, ph(p1, "checkpoint_copy")))
    for n in [*(f"{l}" for l in layers)]:
        total = lin((1, total), (1, out[n]["full_run"]))
    for n in ("validation_full_run", "test_full_run", "checkpoint_full_run"):
        total = lin((1, total), (1, out[n]))
    out["timed_total_estimate"] = total
    return out


def main():
    t1, t2 = sys.argv[1], sys.argv[2]
    res = {}
    for d in sorted(P.glob(f"*_{t1}")):
        name = d.name[: -len(t1) - 1]
        prog = "bp" if name.startswith("bp") else "ff"
        d2 = P / f"{prog}2{name[len(prog):]}_{t2}"
        res[name] = estimate(d, d2, prog)
    if "--out" in sys.argv:
        o = Path(sys.argv[sys.argv.index("--out") + 1])
        if o.exists():
            sys.exit(f"refusing to overwrite {o}")
        o.write_text(json.dumps(res, indent=1) + "\n")
    for name, r in res.items():
        t = r["timed_total_estimate"]
        print(f"{name:12s} est. full: {t['seconds']:7.1f} s  {t['mb']:8.1f} MB(p0)  {t['rounds']:9.0f} rounds"
              + "".join(f" | {n[:14]}: batch {v['per_full_batch']['mb']:.2f} MB {v['per_full_batch']['rounds']:.0f} r {v['per_full_batch']['seconds']:.3f} s"
                        for n, v in r.items() if isinstance(v, dict) and "per_full_batch" in v)
              + f" | chunk {r['inference_per_chunk']['mb']:.2f} MB {r['inference_per_chunk']['rounds']:.0f} r {r['inference_per_chunk']['seconds']:.3f} s")


if __name__ == "__main__":
    main()
