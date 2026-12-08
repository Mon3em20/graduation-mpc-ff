#!/usr/bin/env python3
"""Analyse a TRUNC-INV stress run: count catastrophic failures (error > 1e3 real units... see below) per operation.
usage: trunc_stress_analyze.py <run_dir> [--json out]   A value is 'catastrophic' if |err| > 1.0 (real units, i.e. >> any rounding noise;
true catastrophic errors are +-2^32 real units for truncation wrap-around)."""
import json, math, re, sys
from pathlib import Path
def sg(v): return v - (1 << 64) if v >= (1 << 63) else v
def ref(name, x):
    if name.startswith('div'): return 1 / x
    if name.startswith('rsqrt'): return 1 / math.sqrt(x)
    if name == 'softplus': return max(x, 0) + math.log1p(math.exp(-abs(x)))
    if name == 'sigmoid': return 1 / (1 + math.exp(-x))
    if name == 'exp_neg': return math.exp(-x)
    if name == 'log_1_2': return math.log(x)
    if name == 'sqrt_builtin': return math.sqrt(x)
    if name == 'mul_unit': return x * x
run = Path(sys.argv[1]); t = (run / 'run_stdout.log').read_text()
X, Y = {}, {}
for m in re.finditer(r'^STRESS\.([XY]) (\S+) (.*)$', t, re.M):
    (X if m.group(1) == 'X' else Y)[m.group(2)] = [sg(int(v)) / 65536 for v in m.group(3).strip().strip('[]').split(',')]
rows = []
for n in X:
    xs, ys = X[n], Y[n]
    if n == 'l2norm':
        err = []; R = 128
        for r in range(len(xs) // R):
            row = xs[r * R:(r + 1) * R]; nr = math.sqrt(sum(v * v for v in row))
            err += [ys[r * R + j] - (row[j] / nr if nr > 0 else 0) for j in range(R)]
    else:
        err = [y - ref(n, x) for x, y in zip(xs, ys)]
    ae = sorted(abs(e) for e in err)
    rows.append(dict(name=n, n=len(err), max_abs_err=ae[-1], p999=ae[int(0.999 * len(ae)) - 1], mean_err=sum(err) / len(err), n_gt_1=sum(1 for e in ae if e > 1.0), n_gt_1e3_ulp=sum(1 for e in ae if e > 1e3 / 65536)))
print(f"{'op':14s}{'n':>7s}{'max|err|':>12s}{'p99.9|err|':>12s}{'mean err':>11s}{'#|err|>1':>10s}")
for r in rows: print(f"{r['name']:14s}{r['n']:7d}{r['max_abs_err']:12.3g}{r['p999']:12.3g}{r['mean_err']:+11.2e}{r['n_gt_1']:10d}")
if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(rows, indent=1))
