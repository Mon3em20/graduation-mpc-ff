"""Analytic LOGICAL operator counts of SECURE-FF-MATCHED-v1 (from the program source) and of candidate variants.

Counts are secret-shared ELEMENTS passing through an operator class, not communication.  Bytes/rounds/seconds come from
(a) the measured run (results/mpc/ff/matched/.../secure_ff_measured.json) and (b) the proposed FF-OPBENCH run (not yet run).
Never mix the two: element counts show WHERE work is; they are not a cost model until op costs are measured.
"""
import json
from pathlib import Path

C, D, B, FB = 128, 784, 128, 8           # width, input, batch, final batch
TRIES, NB = 10, 8
OUT = Path(__file__).resolve().parents[2] / "results" / "codesign" / "operator_counts.json"


def train_batch(layer, b, var):
    R = 2 * b
    n = R * C
    d = dict(cmp=0, mul=0, dots=0, trunc_const=0, exp2=0, div=0, log=0, sqrt=0, eq6=0, rand_bits=0, macs=0, matmul_out=0)
    if layer == 2:                                   # frozen layer 1 forward + normalisation
        d["macs"] += R * D * C; d["matmul_out"] += n; d["cmp"] += n; d["mul"] += n
        if var["norm"] == "l2":
            d["cmp"] += n + (C - 1) * R + 2 * R        # abs, max tree, nz/small
            d["mul"] += n + (C - 1) * R + 2 * n + 3 * R  # abs select, tree selects, F*H, u*y (elementwise)
            d["dots"] += R                             # u.u: one communicated element per ROW
            d["div"] += 2 * R; d["sqrt"] += R          # 1/ms, 1/sqrt(s)
        else:                                          # public scale folded into W2
            pass
    din = D if layer == 1 else C
    d["macs"] += R * din * C + din * R * C            # fwd + dW
    d["matmul_out"] += n + din * C
    d["cmp"] += n; d["mul"] += n                       # relu
    d["dots"] += R                                     # goodness dot: one communicated element per row
    d["mul"] += n                                      # dZ = H * coef
    d["trunc_const"] += 2 * (din * C + C)              # (dW*a)*2^-s
    if var["loss"] == "threshold":
        d["cmp"] += R; d["mul"] += 4 * R; d["exp2"] += R; d["div"] += R; d["log"] += R
    else:                                              # symba: one sigmoid per pair, no log
        d["cmp"] += b; d["mul"] += 4 * b; d["exp2"] += b; d["div"] += b
    if layer == 1 or True:                             # secure negative generation + one-hots (both layers)
        if var["neg"] == "baseline":
            d["rand_bits"] += TRIES * NB * b; d["cmp"] += TRIES * 3 * b + b
            d["mul"] += 7 * TRIES * b; d["eq6"] += 2 * 10 * b
        elif var["neg"] == "public_offset":
            d["eq6"] += 10 * b                         # positive one-hot only; negative = public re-indexing
        elif var["neg"] == "onehot_input":
            pass                                       # data owner supplies one-hot labels; neg by re-indexing
    return d


def infer_chunk(var, rows=500):
    d = dict(cmp=0, mul=0, dots=0, trunc_const=0, exp2=0, div=0, log=0, sqrt=0, eq6=50, rand_bits=0, macs=0, matmul_out=0)
    n = rows * C
    d["macs"] += rows * D * C + rows * C * C; d["matmul_out"] += 2 * n
    d["cmp"] += 2 * n; d["mul"] += 2 * n               # two relus
    if var["norm"] == "l2":
        d["cmp"] += n + (C - 1) * rows + 2 * rows
        d["mul"] += n + (C - 1) * rows + 2 * n + 3 * rows
        d["dots"] += rows
        d["div"] += 2 * rows; d["sqrt"] += rows
    d["dots"] += 2 * rows                              # two goodness dots (per row)
    d["cmp"] += 9 * 50                                 # argmax over 10 candidates
    return d


def add(a, b, k=1):
    for key in b: a[key] = a.get(key, 0) + k * b[key]
    return a


def totals(var, drop_layer2=False, val_evals=5):
    tot = {}
    ph = {}
    for layer in (1, 2):
        if layer == 2 and drop_layer2: continue
        d = {}
        add(d, train_batch(layer, B, var), 39 * 5); add(d, train_batch(layer, FB, var), 5)
        ph[f"layer{layer}_training"] = d
    inf = {}
    add(inf, infer_chunk(var), 20 * (val_evals + 1))
    ph["inference_val+test"] = inf
    for d in ph.values(): add(tot, d)
    return ph, tot


VARIANTS = {
    "baseline_SECURE-FF-MATCHED-v1": dict(norm="l2", loss="threshold", neg="baseline"),
    "A_symba": dict(norm="l2", loss="symba", neg="baseline"),
    "B_fixed_scale_norm": dict(norm="fixed", loss="threshold", neg="baseline"),
    "C_public_offset_negatives": dict(norm="l2", loss="threshold", neg="public_offset"),
    "A+B": dict(norm="fixed", loss="symba", neg="baseline"),
    "A+B+C": dict(norm="fixed", loss="symba", neg="public_offset"),
}

if __name__ == "__main__":
    res = {}
    for name, v in VARIANTS.items():
        ph, tot = totals(v)
        res[name] = dict(variant=v, phases=ph, total=tot)
    base = res["baseline_SECURE-FF-MATCHED-v1"]["total"]
    for name, r in res.items():
        r["relative_to_baseline"] = {k: (r["total"][k] / base[k] if base[k] else None) for k in base}
    ph, tot = totals(VARIANTS["baseline_SECURE-FF-MATCHED-v1"], drop_layer2=True)
    res["one_hidden_layer_only(L1 training; inference still 2-layer shown as is)"] = dict(phases=ph, total=tot, note="illustrative only")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    OUT.write_text(json.dumps(res, indent=1))
    b = res["baseline_SECURE-FF-MATCHED-v1"]
    print("baseline totals", {k: int(v) for k, v in b["total"].items()})
    for ph, d in b["phases"].items(): print(ph, {k: int(v) for k, v in d.items() if k in ("cmp", "mul", "trunc_const", "exp2", "log", "div", "eq6", "rand_bits")})
    for name, r in res.items():
        if "relative_to_baseline" in r: print(f"{name:34s}", {k: round(v, 3) for k, v in r["relative_to_baseline"].items() if k in ("cmp", "mul", "exp2", "log", "div", "sqrt", "eq6", "rand_bits")})
