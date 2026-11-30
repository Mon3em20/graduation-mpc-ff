"""Independent references for the Secure FF pre-scaling validation (SECURE-FF-PRESCALE-v1).

Pure Python (no numpy/torch/MP-SPDZ).  Contains
  * the deterministic normalisation fixtures,
  * float / PyTorch-compatible normalisation references,
  * fixed-point (sfix(16,31)) *emulators* of the existing (Tiny v1) and the new
    stable normalisation,
  * negative-label, candidate-embedding and all-candidate inference references.
Emulators model quantization only; they are NOT proofs of MP-SPDZ behaviour.
"""
import math

ULP = 2.0 ** -16
WIDTH = 128
EPS = 1e-6   # F.normalize eps in src/baselines/ff.py


def q(x):
    """Round to nearest sfix(16,31) value."""
    return round(x / ULP) * ULP


# --------------------------------------------------------------------------
# Normalisation fixtures: every row has 128 components (width of the target
# hidden layers).  Values are multiples of 2^-16 (exactly representable).
# --------------------------------------------------------------------------
def _row(*pairs, fill=0.0):
    row = [fill] * WIDTH
    for index, value in pairs:
        row[index] = value
    return row


def _lcg(seed):
    state = seed
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        yield state >> 40  # 24 random bits


def _dense(seed, scale, zero_fraction=0.0):
    gen = _lcg(seed)
    row = []
    for _ in range(WIDTH):
        u = next(gen) / 2 ** 24
        z = next(gen) / 2 ** 24
        value = 0.0 if z < zero_fraction else q(u * scale)
        row.append(value)
    return row


NORM_CASES = [
    ("all_zero", _row()),
    ("single_min_2^-16", _row((5, 2.0 ** -16))),
    ("single_2^-9", _row((7, 2.0 ** -9))),
    ("single_2^-8", _row((7, 2.0 ** -8))),
    ("single_1", _row((0, 1.0))),
    ("single_max_region_1000", _row((127, 1000.0))),
    ("two_2^-9", _row((3, 2.0 ** -9), (90, 2.0 ** -9))),
    ("three_2^-9", _row((3, 2.0 ** -9), (60, 2.0 ** -9), (90, 2.0 ** -9))),
    ("four_2^-9", _row((3, 2.0 ** -9), (40, 2.0 ** -9), (60, 2.0 ** -9), (90, 2.0 ** -9))),
    ("single_2^-10", _row((11, 2.0 ** -10))),
    ("near_min_mixed", _row((1, 2.0 ** -16), (2, 2 * 2.0 ** -16), (3, 3 * 2.0 ** -16),
                            (100, 2.0 ** -15))),
    ("around_2^-9_2^-8", _row((0, 2.0 ** -9), (1, 2.0 ** -8), (2, 3 * 2.0 ** -9),
                              (50, 1.5 * 2.0 ** -8), (51, 2.0 ** -9))),
    ("tiny_plus_moderate", _row((0, 2.0 ** -16), (1, 0.5), (2, 2.0 ** -10), (3, 1.5),
                                (100, 2.0 ** -9), (101, 0.25))),
    ("wide_dynamic_range", _row((0, 100.0), (1, 2.0 ** -10), (2, 2.0 ** -16), (3, q(0.01)),
                                (4, 3.5))),
    ("relu_like_dense_zero_half", _dense(11, 2.0, zero_fraction=0.5)),
    ("dense_128_uniform_0_1", _dense(22, 1.0)),
    ("dense_128_tiny_all_2^-9", [2.0 ** -9] * WIDTH),
    ("dense_128_small_0_2^-8", _dense(33, 2.0 ** -8)),
    ("dense_128_trained_like_0_0.25", _dense(44, 0.25, zero_fraction=0.4)),
]


# --------------------------------------------------------------------------
# Float references
# --------------------------------------------------------------------------
def torch_normalize(row, eps=EPS):
    """F.normalize(p=2, dim=1, eps=1e-6): h / max(||h||, eps)."""
    norm = math.sqrt(sum(v * v for v in row))
    return [v / max(norm, eps) for v in row]


def math_normalize(row):
    """Mathematical unit vector; all-zero stays zero."""
    norm = math.sqrt(sum(v * v for v in row))
    return [0.0] * len(row) if norm == 0 else [v / norm for v in row]


# --------------------------------------------------------------------------
# Fixed-point emulators of the two normalisation schemes (quantization only)
# --------------------------------------------------------------------------
def emulate_v0(row):
    """Tiny v1: g = round(sum h^2) (one truncation), scale = q(1/sqrt(g)), 0 if g == 0.
    Deterministic round-to-nearest stands in for the probabilistic truncation, so
    for g between 0.5 ulp and 1 ulp the real run is *random* (0 or 1 ulp)."""
    g = q(sum(v * v for v in row))
    if g <= 0:
        return [0.0] * len(row)
    scale = q(1.0 / math.sqrt(g))
    return [q(v * scale) for v in row]


def emulate_v1(row):
    """Stable max-scaled scheme of ff_prescale.mpc (l2_normalize_v1)."""
    m = max(abs(v) for v in row)
    if m == 0:
        return [0.0] * len(row)
    c = 256.0 if m < 2.0 ** -8 else 1.0
    inv = q(1.0 / (m * c))
    u = [q(v * c * inv) for v in row]
    s = q(sum(v * v for v in u))
    r = q(1.0 / math.sqrt(s))
    return [q(v * r) for v in u]


def ulp_error(actual, expected):
    return max(abs(a - b) for a, b in zip(actual, expected)) / ULP


# --------------------------------------------------------------------------
# math / softplus / sigmoid / rsqrt / argmax fixtures and references
# --------------------------------------------------------------------------
SOFTPLUS_GRID = [q(-8 + 0.25 * i) for i in range(65)] + \
    [-10.0, 10.0, -12.0, 12.0, -16.0, 16.0, -20.0, 20.0, -24.0, 24.0]
RSQRT_GRID = [q(v) for v in (2.0 ** -16, 2.0 ** -12, 2.0 ** -8, 0.0625, 0.15, 0.25, 0.5, 0.75,
                             1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.25, 9.2, 16.0, 25.0, 32.0,
                             50.0, 64.0, 100.0, 128.0, 256.0, 1000.0, 10000.0, 16000.0)]
ARGMAX_ROWS = [
    [0.1, 0.5, 0.9, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],            # max at 2
    [1.0, 2.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],            # three-way tie 2,3,4 -> 2
    [0.5] * 10,                                                     # all equal -> 0
    [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],            # max at 9
    [9.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],            # max at 0
    [-3.0, -2.0, -1.0, -5.0, -1.0, -7.0, -8.0, -9.0, -4.0, -6.0],  # negatives, tie 2,4 -> 2
    [2.0, 1.0, 1.5, 0.0, 1.0, 1.0, 0.5, 2.0 + ULP, 0.0, 0.0],      # 1-ulp lead at 7
    [2.0, 1.0, 1.5, 2.0 + ULP, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0],      # 1-ulp lead at 3, tie below
]


def softplus(x):
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def argmax_first(values):
    best = 0
    for i, v in enumerate(values):
        if v > values[best]:
            best = i
    return best


# --------------------------------------------------------------------------
# Negative label generation
# --------------------------------------------------------------------------
def negative_label(y, r):
    """Plaintext baseline mapping: (labels + offset) % 10 with offset in 1..9."""
    assert 0 <= y <= 9 and 1 <= r <= 9
    return (y + r) % 10


MAPPING_Y = [y for r in range(1, 10) for y in range(10)]
MAPPING_R = [r for r in range(1, 10) for y in range(10)]
N_RANDOM = 9000
RANDOM_Y = [i % 10 for i in range(N_RANDOM)]


def chi_square_uniform(counts):
    expected = sum(counts) / len(counts)
    return sum((c - expected) ** 2 / expected for c in counts)


# chi-square critical values, p = 0.001 (so a correct generator fails a run
# with probability 0.1 %); degrees of freedom -> value
CHI2_CRIT_P001 = {8: 26.124, 80: 120.099}


def rejection_acceptance_probability():
    """P(u < 252) for u uniform on 8 bits, and the failure probability of 10 tries."""
    p_reject = 4 / 256
    return 1 - p_reject, p_reject ** 10


def exact_offset_distribution():
    """Distribution of r = 1 + (u mod 9) conditioned on u < 252 (exact, enumerated)."""
    counts = [0] * 9
    for u in range(252):
        counts[u % 9] += 1
    return [c / 252 for c in counts]


# --------------------------------------------------------------------------
# Candidate embedding and all-candidate inference (src/baselines/ff.py)
# --------------------------------------------------------------------------
def add_label(image, label):
    """add_label(): first ten pixels zero, pixel `label` set to 1."""
    x = list(image)
    for j in range(10):
        x[j] = 0.0
    x[label] = 1.0
    return x


def matvec_rows(X, W, b, quantize):
    """X [R x din] @ W [din x dout] + b ; `quantize` models one truncation per dot."""
    din, dout = len(W), len(W[0])
    cols = list(zip(*W))
    out = []
    for row in X:
        z = []
        for j in range(dout):
            acc = sum(a * w for a, w in zip(row, cols[j]))
            z.append(quantize(quantize(acc) + b[j]))
        out.append(z)
    return out


def forward_layers(X, params, mode):
    """mode 'float': IEEE double + torch-compatible normalisation;
    mode 'fixed': sfix(16,31) quantization emulator with the V1 normalisation."""
    ident = (lambda v: v) if mode == "float" else q
    cur = [list(r) for r in X]
    goods, norms = [], []
    for W, b in params:
        Z = matvec_rows(cur, W, b, ident)
        H = [[v if v > 0 else 0.0 for v in row] for row in Z]
        goods.append([ident(sum(v * v for v in row)) for row in H])
        cur = ([torch_normalize(row) for row in H] if mode == "float"
               else [emulate_v1(row) for row in H])
        norms.append(cur)
    return goods, norms


def candidate_scores(image, params, mode):
    """S(c, x) = sum over layers of goodness; one row per candidate label."""
    X = [add_label(image, c) for c in range(10)]
    goods, _ = forward_layers(X, params, mode)
    return [sum(g[c] for g in goods) for c in range(10)]


def quantize_params(model):
    return [([[q(v) for v in row] for row in model["W1"]], [q(v) for v in model["b1"]]),
            ([[q(v) for v in row] for row in model["W2"]], [q(v) for v in model["b2"]])]


def float_params(model):
    return [(model["W1"], model["b1"]), (model["W2"], model["b2"])]
