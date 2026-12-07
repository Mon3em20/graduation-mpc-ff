"""Deterministic test vectors for the TRUNC-INV numerical study (pure Python; shared by the MPC program and the offline analysis).
All inputs are RAW integers on the sfix(16,31) grid (value = raw / 65536).  Seed fixed => the program and the analysis agree."""
import math
import random

F = 16
ONE = 1 << F
SEED = 20261201


def q(x):
    return int(round(x * ONE))


def logu(rng, lo, hi, n, sign=False):
    out = []
    for _ in range(n):
        v = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        if sign and rng.random() < 0.5:
            v = -v
        out.append(q(v))
    return out


def build():
    rng = random.Random(SEED)
    T = {}
    # 1. products over many magnitude ranges (results stay well inside the range)
    T['mul_typical'] = dict(op='mul', a=logu(rng, 0.01, 20, 512, True), b=logu(rng, 0.01, 20, 512, True))
    T['mul_small'] = dict(op='mul', a=logu(rng, 2 ** -12, 0.05, 256, True), b=logu(rng, 2 ** -12, 0.05, 256, True))
    # 2. same product repeated: distribution of the probabilistic-truncation error of ONE fixed product
    a0, b0 = q(0.123456), q(0.718281)
    T['mul_repeat_pos'] = dict(op='mul', a=[a0] * 2048, b=[b0] * 2048)
    T['mul_repeat_neg'] = dict(op='mul', a=[-a0] * 2048, b=[b0] * 2048)
    T['mul_half_ulp'] = dict(op='mul', a=[q(0.5)] * 1024, b=[1] * 1024)        # exact product = 0.5 ulp
    T['mul_sub_ulp'] = dict(op='mul', a=[1] * 512, b=[1] * 512)                # 2^-32 -> 0 w.p. 1-2^-16
    # 2b. failure frequency vs magnitude: the SAME large product 4096 times (+/- signs); pre-truncation raw = value * 2^32
    for name, v in (('rep_1e2', 1.0e2), ('rep_1e4', 1.0e4), ('rep_1e6', 1.0e6), ('rep_1e8', 1.0e8), ('rep_2.68e8', 2.68e8)):
        a = q(math.sqrt(v)); b = q(math.sqrt(v) * 0.9999)
        T['mul_' + name] = dict(op='mul', a=[a] * 2048 + [-a] * 2048, b=[b] * 4096)
    # 3. range probe: products approaching and exceeding the limits (a, b individually < 2^15)
    prods = [4000., 8000., 12000., 16000., 16383., 16385., 20000., 24000., 30000., 32000., 32767., 40000., 60000., 1e5, 1e6, 1e7, 1e8, 2.0e8, 2.68e8]
    T['mul_range'] = dict(op='mul', a=[q(math.sqrt(p)) for p in prods], b=[q(math.sqrt(p)) for p in prods])
    T['mul_range_neg'] = dict(op='mul', a=[q(math.sqrt(p)) for p in prods], b=[-q(math.sqrt(p)) for p in prods])
    # 4. dot products / goodness (sum of squares of 128 ReLU outputs) with growing magnitude
    for name, hi in (('dot_small', 0.5), ('dot_mid', 2.0), ('dot_big', 8.0), ('dot_near', 17.0), ('dot_over', 22.0)):
        v = [q(rng.uniform(0, hi)) for _ in range(128)]
        T[name] = dict(op='dot', a=v, b=v)                                  # goodness-like: sum h^2
    for name, S in (('dot_ring_1e9', 1.0e9), ('dot_ring_2.0e9', 2.0e9), ('dot_ring_2.14e9', 2.14e9), ('dot_ring_2.2e9', 2.2e9),
                    ('dot_ring_4e9', 4.0e9), ('dot_ring_1e10', 1.0e10)):
        v = [q(math.sqrt(S / 64))] * 64
        T[name] = dict(op='dot', a=v, b=v)                                  # exact sum = S; raw before truncation = S * 2^32
    T['dot_784'] = dict(op='dot', a=[q(rng.uniform(0, 1)) for _ in range(784)], b=[q(rng.uniform(-0.04, 0.04)) for _ in range(784)])
    T['matmul_16x64x16'] = dict(op='matmul', A=[[q(rng.uniform(0, 1)) for _ in range(64)] for _ in range(16)],
                                B=[[q(rng.uniform(-0.1, 0.1)) for _ in range(16)] for _ in range(64)])
    # 5. repeated multiplication chain (error accumulation): x <- x * c, 200 steps, c secret
    T['chain_099'] = dict(op='chain', a=[q(5.0)], c=q(0.99), steps=200)
    T['chain_101'] = dict(op='chain', a=[q(1.0)], c=q(1.01), steps=200)
    # 6. non-linear functions used by the programs
    T['div'] = dict(op='div', a=logu(rng, 2 ** -10, 2 ** 13, 256))
    T['sqrt'] = dict(op='sqrt', a=logu(rng, 1.0, 130.0, 128))
    T['sqrt_wide'] = dict(op='sqrt', a=logu(rng, 2 ** -8, 2 ** 13, 128))
    T['rsqrt_newton'] = dict(op='rsqrt', a=logu(rng, 1.0, 130.0, 128))
    T['exp_neg'] = dict(op='expneg', a=logu(rng, 0.01, 12.0, 128))
    T['log1p_e'] = dict(op='log1pexp', a=[q(rng.uniform(-12, 12)) for _ in range(128)])      # softplus(u) via the program's helper
    T['l2norm_unit'] = dict(op='l2norm', A=[[q(max(0.0, rng.gauss(0.5, 0.5))) for _ in range(128)] for _ in range(8)])
    T['l2norm_scaled'] = dict(op='l2norm', A=[[q(max(0.0, rng.gauss(0.5, 0.5)) * s) for _ in range(128)]
                                                for s in (2 ** -9, 2 ** -6, 0.1, 1.0, 10.0, 100.0, 500.0, 1000.0)])
    return T
