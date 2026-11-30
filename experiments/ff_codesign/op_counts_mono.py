"""Logical operator counts for a Mono-Forward-style SECURE variant (candidate E; ESTIMATE from the algorithm, no secure program exists).

2 hidden layers of 128, heads M_i (128x10, no bias), local softmax cross-entropy per layer, both layers updated every batch,
single forward pass, no negative data, no normalisation.  Same epochs as the FF baseline (5 epochs, 40 batches of 128 + 1 of 8).
Counted in the same classes as op_counts.py; the softmax uses max-subtraction (9 comparisons per row), exp2 per class and one division per row.
"""
import json
from pathlib import Path
C, D, K = 128, 784, 10
OUT = Path(__file__).resolve().parents[2] / "results" / "codesign" / "operator_counts_mono_estimate.json"


def batch(b):
    d = dict(cmp=0, mul=0, trunc_const=0, exp2=0, div=0, log=0, sqrt=0, eq6=0, rand_bits=0, macs=0, matmul_out=0)
    n = b * C
    for din in (D, C):
        d["macs"] += b * din * C * 2 + b * C * K * 2 + b * K * C            # fwd, dW, head fwd, head grad, dh
        d["matmul_out"] += n + b * K + din * C + C * K + n
        d["cmp"] += n                                                         # relu (mask reused as derivative)
        d["mul"] += n + n                                                     # relu product, dh * mask
        d["cmp"] += 9 * b                                                     # softmax max
        d["exp2"] += b * K; d["div"] += b                                     # softmax
        d["trunc_const"] += 2 * (din * C + C + C * K)                         # SGD update constants
    d["eq6"] += 10 * b                                                        # secret one-hot of the label (shared by both heads)
    return d


def infer(n_samples):
    d = dict(cmp=0, mul=0, exp2=0, div=0, macs=0)
    n = n_samples * C
    d["macs"] = n_samples * (D * C + C * C + 2 * C * K)
    d["cmp"] = 2 * n + 9 * n_samples * 0 + 9 * n_samples                      # two relus + argmax over 10 summed logits
    d["mul"] = 2 * n
    return d


tot = {}
for b, reps in ((128, 39 * 5), (8, 5)):
    for k, v in batch(b).items(): tot[k] = tot.get(k, 0) + v * reps
inf = {}
for _ in range(6):
    for k, v in infer(1000).items(): inf[k] = inf.get(k, 0) + v
res = dict(training=tot, inference=inf, total={k: tot.get(k, 0) + inf.get(k, 0) for k in set(tot) | set(inf)},
           note="estimate from the algorithm; epochs = 5; both layers updated jointly so 200 updates (FF baseline: 400)")
if not OUT.exists():
    OUT.write_text(json.dumps(res, indent=1))
base = json.load(open(OUT.with_name("operator_counts.json")))["baseline_SECURE-FF-MATCHED-v1"]["total"]
for k in ("cmp", "mul", "exp2", "div", "eq6", "rand_bits", "sqrt", "log", "macs", "trunc_const"):
    print(f"{k:12s} mono {res['total'].get(k,0):>14,.0f} baseline {base[k]:>14,.0f} ratio {res['total'].get(k,0)/base[k]:.3f}")
