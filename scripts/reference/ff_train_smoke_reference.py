"""Independent references for SECURE-FF-TRAIN-SMOKE-v1.

Part 1 (pure Python): rejection-sampler logic, secret negative one-hot embedding, and statistics
used to audit the randomness.  Part 2 (training step reference, float64 + fixed-point emulator) is
added below and needs numpy (available in the project venv; tests skip without it).
Emulators model quantisation only, never the real MP-SPDZ behaviour.
"""
import math
import random

ULP = 2.0 ** -16
N_BITS, TRIES, ACCEPT_BELOW = 8, 10, 252
PIXELS = 784


def q(x):
    return round(x / ULP) * ULP


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------
def bits_of(u):
    return [(u >> i) & 1 for i in range(N_BITS)]


def candidate(u):
    """(accept, r) of one candidate byte, exactly as the plaintext definition: accept iff u < 252,
    r = 1 + (u mod 9)."""
    return int(u < ACCEPT_BELOW), 1 + (u % 9)


def candidate_in_mpc_arithmetic(bits):
    """The same quantities computed with the arithmetic used inside the MPC program."""
    accept = 1 - bits[2] * bits[3] * bits[4] * bits[5] * bits[6] * bits[7]
    w = sum(pow(2, i, 9) * bits[i] for i in range(N_BITS))
    w = w - 9 * int(w >= 9) - 9 * int(w >= 18) - 9 * int(w >= 27)
    return accept, w + 1


def select_reference(us):
    """First accepted candidate of TRIES bytes; (r, fail, first_accepted_try)."""
    for t, u in enumerate(us):
        accept, r = candidate(u)
        if accept:
            return r, 0, t
    return 1, 1, None


def det_cases():
    """Deterministic test vectors for the in-MPC selection logic (each is TRIES bytes)."""
    cases = []
    for v in range(256):                       # every possible first byte
        cases.append([v] + [(7 * v + 13 * t) % 252 for t in range(1, TRIES)])
    for t in range(1, TRIES):                  # first acceptance at try t, later tries differ
        rej = [252, 253, 254, 255]
        seq = [rej[(s + t) % 4] for s in range(t)] + [17 * t + 3] + [(101 + 5 * s) % 252 for s in range(TRIES - t - 1)]
        cases.append(seq)
    cases.append([252 + (s % 4) for s in range(TRIES)])           # all rejected -> fallback
    cases.append([255] * TRIES)
    rng = random.Random(1234)
    for _ in range(160):
        cases.append([rng.randrange(256) for _ in range(TRIES)])
    cases.append([252] * (TRIES - 1) + [251])                     # last try accepted
    cases.append([252] * (TRIES - 1) + [0])
    return cases


def det_input_lines(cases):
    """Per (try, bit): one line with N 0/1 integers (t major), the order read by `sampler det`."""
    lines = []
    for t in range(TRIES):
        for i in range(N_BITS):
            lines.append([bits_of(c[t])[i] for c in cases])
    return lines


def exact_offset_probabilities():
    """Distribution of the sampler output (incl. fallback) as exact fractions."""
    from fractions import Fraction
    p_rej = Fraction(4, 256)
    p_fail = p_rej ** TRIES
    probs = {r: Fraction(0) for r in range(1, 10)}
    for t in range(TRIES):
        for u in range(ACCEPT_BELOW):
            probs[1 + u % 9] += (p_rej ** t) * Fraction(1, 256)
    probs[1] += p_fail
    return probs, p_fail


# ---------------------------------------------------------------------------
# Negative embedding
# ---------------------------------------------------------------------------
def negative_label(y, r):
    assert 0 <= y <= 9 and 1 <= r <= 9
    return (y + r) % 10


def add_label(image, label):
    """src/baselines/ff.py::add_label for one image: zero the first ten features, set `label` to 1."""
    x = list(image)
    for j in range(10):
        x[j] = 0.0
    x[label] = 1.0
    return x


def synthetic_images(n, seed=20261123):
    """n deterministic 784-pixel images in multiples of 2^-8; the first ten features are non-zero
    and different from 0/1 so that a failure to overwrite them is detectable."""
    rng = random.Random(seed)
    images = []
    for i in range(n):
        row = [rng.randrange(0, 257) / 256.0 if rng.random() < 0.3 else 0.0 for _ in range(PIXELS)]
        for j in range(10):
            row[j] = 0.25 + (j + 1) / 64.0
        images.append(row)
    return images


EMBED_Y = [y for r in range(1, 10) for y in range(10)]
EMBED_R = [r for r in range(1, 10) for y in range(10)]
EMBED_IMAGES = synthetic_images(90)
EMBED_PROD_LABEL_PATTERNS = {
    "zeros": [0] * 90, "nines": [9] * 90, "mixed": [(7 * i + 3) % 10 for i in range(90)],
}


def embed_reference(image, y, r):
    yn = negative_label(y, r)
    return {"yneg": yn, "onehot_neg": [int(j == yn) for j in range(10)],
            "xneg": add_label(image, yn), "xpos": add_label(image, y)}


# ---------------------------------------------------------------------------
# Randomness statistics (Python-side tests on opened random bits)
# ---------------------------------------------------------------------------
def bit_statistics(rows):
    """rows: list of samples, each a list of 80 bits (try-major).  Returns the largest |z| of
    (a) per-position bias, (b) pairwise correlation over all 3160 position pairs, (c) lag-1 serial
    correlation per position, plus duplicate sample count; with the Bonferroni critical |z|."""
    n, m = len(rows), len(rows[0])
    cols = list(zip(*rows))
    sums = [sum(c) for c in cols]
    z_bias = max(abs(s - n / 2) / math.sqrt(n / 4) for s in sums)
    z_pair = 0.0
    for a in range(m):
        ca = cols[a]
        for b in range(a + 1, m):
            cb = cols[b]
            both = sum(x & y for x, y in zip(ca, cb))
            # for independent fair bits, cov = both/n - 1/4, var of the mean of x*y ~ 1/16 /n
            z = abs(both - n / 4) / math.sqrt(n * (3 / 16))
            z_pair = max(z_pair, z)
    z_serial = 0.0
    for c in cols:
        agree = sum(1 for x, y in zip(c, c[1:]) if x == y)
        z_serial = max(z_serial, abs(agree - (n - 1) / 2) / math.sqrt((n - 1) / 4))
    duplicates = n - len({tuple(r) for r in rows})
    tests = m + m * (m - 1) // 2 + m
    # two-sided Bonferroni at family-wise alpha = 0.001
    critical = _normal_two_sided_critical(0.001 / tests)
    return {"z_bias": z_bias, "z_pair": z_pair, "z_serial": z_serial, "duplicates": duplicates,
            "n": n, "n_tests": tests, "critical_z": critical, "ones_fraction": sum(sums) / (n * m)}


def _normal_two_sided_critical(alpha):
    """|z| with two-sided tail probability alpha (bisection on erfc)."""
    lo, hi = 0.0, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if math.erfc(mid / math.sqrt(2)) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


# ===========================================================================
# Part 2: layer-wise training step reference (numpy float64) and fixed-point emulator
# ===========================================================================
THETA = 2.0
LR = 0.01
EPS = 1e-6


def _np():
    import numpy as np
    return np


def sgd_constants(lr, batch):
    """lr/B = a * 2^-s with a in [0.5, 1) quantised to sfix, as in ff_train_smoke.mpc."""
    s = int(math.floor(math.log(1.0 / (lr / batch), 2)))
    a = (lr / batch) * 2 ** s
    return q(a), s


def build_rows(np, images, labels, offsets):
    """Positive rows 0..B-1 (true label), negative rows B..2B-1 ((y + r) % 10), add_label semantics."""
    pos = images.copy()
    neg = images.copy()
    pos[:, :10] = 0.0
    neg[:, :10] = 0.0
    pos[np.arange(len(labels)), labels] = 1.0
    neg[np.arange(len(labels)), (labels + offsets) % 10] = 1.0
    return np.concatenate([pos, neg])


def np_softplus(np, x):
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def np_sigmoid(np, x):
    e = np.exp(-np.abs(x))
    return np.where(x > 0, 1.0 / (1.0 + e), e / (1.0 + e))


def l2_rows(np, h):
    norm = np.sqrt((h * h).sum(1, keepdims=True))
    return h / np.maximum(norm, EPS)


def layer_step(np, X, W, b, batch, lr, fixed=None):
    """One local FF SGD step.  fixed=None: exact float64.  fixed='nearest'/'expected': emulate the
    sfix(16,31) quantisation points of the MPC program (round-to-nearest stands in for the
    probabilistic truncation); 'expected' leaves the final lr*dW step unrounded (the mean of the
    stochastic rounding), 'nearest' rounds it."""
    qf = (lambda x: np.round(x / ULP) * ULP) if fixed else (lambda x: x)
    rows = 2 * batch
    Z = qf(qf(X @ W) + b)
    H = np.where(Z > 0, Z, 0.0)
    G = qf((H * H).sum(1))
    U = np.concatenate([qf(THETA - G[:batch]), qf(G[batch:] - THETA)])
    SP = qf(np_softplus(np, U))
    SG = qf(np_sigmoid(np, U))
    loss = qf(SP.sum() / batch)
    coef = np.concatenate([qf(SG[:batch] * -2.0), qf(SG[batch:] * 2.0)])
    dZ = qf(H * coef[:, None])
    dW = qf(X.T @ dZ)
    db = qf(dZ.sum(0))
    if fixed:
        a, s = sgd_constants(lr, batch)
        step_w, step_b = qf(dW * a) * 2.0 ** -s, qf(db * a) * 2.0 ** -s
        if fixed == "nearest":
            step_w, step_b = qf(step_w), qf(step_b)
    else:
        step_w, step_b = dW * (lr / batch), db * (lr / batch)
    return {"Z": Z, "H": H, "g": G, "u": U, "softplus": SP, "sigmoid": SG, "loss": float(loss),
            "dW": dW, "db": db, "delta_W": step_w, "delta_b": step_b,
            "W_new": W - step_w, "b_new": b - step_b}


def train_step(model, images, labels, offsets, layers, lr=LR, fixed=None):
    """Layer-wise step exactly as `ff_train_smoke.mpc train`: L1 and/or L2; layer 2 sees the
    L2-normalised output of layer 1 computed with layer 1's CURRENT (possibly just updated) parameters."""
    np = _np()
    qf = (lambda x: np.round(x / ULP) * ULP) if fixed else (lambda x: x)
    batch = len(labels)
    images = qf(np.asarray(images, dtype=np.float64))
    labels = np.asarray(labels)
    offsets = np.asarray(offsets)
    W1, b1 = qf(np.asarray(model["W1"], dtype=np.float64)), qf(np.asarray(model["b1"], dtype=np.float64))
    W2, b2 = qf(np.asarray(model["W2"], dtype=np.float64)), qf(np.asarray(model["b2"], dtype=np.float64))
    X1 = build_rows(np, images, labels, offsets)
    out = {"initial": {"W1": W1, "b1": b1, "W2": W2, "b2": b2}}
    if "1" in layers:
        r = layer_step(np, X1, W1, b1, batch, lr, fixed)
        out["L1"] = r
        W1, b1 = r["W_new"], r["b_new"]
    if "2" in layers:
        H1 = np.where(qf(qf(X1 @ W1) + b1) > 0, qf(qf(X1 @ W1) + b1), 0.0)
        X2 = l2_rows(np, H1)
        if fixed:
            X2 = np.round(X2 / ULP) * ULP
        r = layer_step(np, X2, W2, b2, batch, lr, fixed)
        out["L2"] = r
    return out


def chi_square_uniform_counts(counts):
    expected = sum(counts) / len(counts)
    return sum((c - expected) ** 2 / expected for c in counts)
