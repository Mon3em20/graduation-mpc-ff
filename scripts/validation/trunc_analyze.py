#!/usr/bin/env python3
"""Offline analysis of a TRUNC-INV numeric run: compare revealed RAW sfix integers with an exact reference.
usage: trunc_analyze.py <run_dir> [--json out.json]     (reads run_stdout.log; recomputes inputs from trunc_vectors.py)"""
import json, math, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import trunc_vectors as TV

ULP = 2.0 ** -16


def signed(v):
    return v - (1 << 64) if v >= (1 << 63) else v


def parse(log):
    out = {}
    for m in re.finditer(r'^TRUNC\.RAW (\S+) (.*)$', log, re.M):
        body = m.group(2).strip().strip('[]')
        out[m.group(1)] = [signed(int(x)) for x in body.split(',') if x.strip()]
    return out


def reference(t):
    """exact reference values (floats) for a test; exact integer arithmetic where the operation is linear."""
    op = t['op']
    f = lambda xs: [x / 65536 for x in xs]
    if op == 'mul':
        return [a * b / 2 ** 32 for a, b in zip(t['a'], t['b'])]
    if op == 'dot':
        return [sum(a * b for a, b in zip(t['a'], t['b'])) / 2 ** 32]
    if op == 'matmul':
        A, B = t['A'], t['B']
        return [sum(A[i][k] * B[k][j] for k in range(len(B))) / 2 ** 32 for i in range(len(A)) for j in range(len(B[0]))]
    if op == 'chain':
        x, c, out = t['a'][0] / 65536, t['c'] / 65536, []
        for i in range(t['steps']):
            x *= c
            if (i + 1) % 20 == 0:
                out.append(x)
        return out
    if op == 'div':
        return [1 / x for x in f(t['a'])]
    if op == 'sqrt':
        return [math.sqrt(x) for x in f(t['a'])]
    if op == 'rsqrt':
        return [1 / math.sqrt(x) for x in f(t['a'])]
    if op == 'expneg':
        return [math.exp(-x) for x in f(t['a'])]
    if op == 'log1pexp':
        return [max(x, 0) + math.log1p(math.exp(-abs(x))) for x in f(t['a'])]
    if op == 'l2norm':
        res = []
        for row in t['A']:
            r = f(row); n = math.sqrt(sum(x * x for x in r))
            res += [x / n if n > 0 else 0.0 for x in r]
        return res
    raise ValueError(op)


def stats(name, t, raw):
    ref = reference(t)
    n = len(ref)
    if len(raw) != n:
        return dict(name=name, op=t['op'], n=n, error='length mismatch %d vs %d' % (len(raw), n))
    errs = [(r * ULP - e) / ULP for r, e in zip(raw, ref)]        # error in ulps (2^-16)
    ae = sorted(abs(e) for e in errs)
    rel = [abs(r * ULP - e) / abs(e) for r, e in zip(raw, ref) if abs(e) > 1e-300]
    big = sum(1 for e in errs if abs(e) > 1.0 + 1e-6)
    return dict(name=name, op=t['op'], n=n, mean_err_ulp=sum(errs) / n, max_abs_err_ulp=ae[-1], median_abs_err_ulp=ae[n // 2],
                p99_abs_err_ulp=ae[min(n - 1, int(0.99 * n))], max_rel_err=max(rel) if rel else None,
                n_gt_1ulp=big, n_gt_2ulp=sum(1 for e in errs if abs(e) > 2.0), n_gt_1e6ulp=sum(1 for e in errs if abs(e) > 1e6),
                ref_min=min(ref), ref_max=max(ref))


def main():
    run = Path(sys.argv[1]); log = (run / 'run_stdout.log').read_text()
    T = TV.build(); R = parse(log)
    rows = [stats(n, t, R[n]) if n in R else dict(name=n, op=t['op'], error='missing') for n, t in T.items()]
    if '--json' in sys.argv:
        Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(rows, indent=1))
    print(f"{'test':22s}{'op':9s}{'n':>6s}{'mean_ulp':>10s}{'max|ulp|':>12s}{'p99|ulp|':>10s}{'max_rel':>10s}{'>1ulp':>7s}{'>2ulp':>7s}{'ref range':>26s}")
    for r in rows:
        if 'error' in r:
            print(r['name'], r['error']); continue
        print(f"{r['name']:22s}{r['op']:9s}{r['n']:6d}{r['mean_err_ulp']:+10.3f}{r['max_abs_err_ulp']:12.3g}{r['p99_abs_err_ulp']:10.3g}"
              f"{(r['max_rel_err'] or 0):10.2e}{r['n_gt_1ulp']:7d}{r['n_gt_2ulp']:7d}{r['ref_min']:13.4g}..{r['ref_max']:<12.4g}")


if __name__ == '__main__':
    main()
