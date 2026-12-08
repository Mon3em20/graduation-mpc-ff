"""Pure-Python references and group definitions for FF-OPBENCH-v2 (no MP-SPDZ import, no execution of anything).

Used by scripts/build_ff_opbench_v2.py (to emit self-test expectations) and by tests/test_ff_opbench_v2.py.
"""
import math
import random

C = 128              # hidden width
B = 128              # batch
ROWS = 2 * B         # positive + negative rows of one training batch
CAND = 500           # rows of one inference chunk (10 candidates x 50 samples)
IMG = 784
THETA = 2.0
FIXED_SCALE = THETA ** -0.5     # c = 1/sqrt(theta), the public scale folded into W2
LR_CANDIDATE = 0.03


# ---------------------------------------------------------------- negative-label references
def rot_index(j, r):
    """source index of output slot j when a one-hot is cyclically shifted by public r:  out[j] = in[(j - r) mod 10].
    Written with one comparison and no modulus, exactly as the MPC code computes it (regint compare)."""
    idx = j - r
    return idx + 10 * (1 if idx < 0 else 0)


def onehot_ref(y):
    return [1 if j == y else 0 for j in range(10)]


def neg_onehot_public_shift_ref(y, r):
    """negative one-hot obtained by re-indexing the positive one-hot; must equal onehot((y + r) mod 10)."""
    pos = onehot_ref(y)
    return [pos[rot_index(j, r)] for j in range(10)]


def negative_label_ref(y, r):
    return (y + r) % 10


# ---------------------------------------------------------------- numeric references (float)
def relu_ref(v):
    return [x if x > 0 else 0.0 for x in v]


def rows_max_abs_ref(rows):
    return [max(abs(x) for x in r) for r in rows]


def l2_normalize_ref(rows):
    out = []
    for r in rows:
        n = math.sqrt(sum(x * x for x in r))
        out.append([x / n if n > 0 else 0.0 for x in r])
    return out


def softplus_ref(u):
    return max(u, 0.0) + math.log1p(math.exp(-abs(u)))


def sigmoid_ref(u):
    return 1.0 / (1.0 + math.exp(-u))


def matmul_ref(A, W):
    return [[sum(a * W[k][j] for k, a in enumerate(row)) for j in range(len(W[0]))] for row in A]


def weight_update_consts(lr, b):
    """(A, S, shift): lr/b = A * 2^-shift with A in [0.5, 1) -- identical to ff_matched.mpc train_batch."""
    shift = int(math.floor(math.log(1.0 / (lr / b), 2)))
    a = (lr / b) * 2 ** shift
    assert 0.5 <= a < 1.0 and 2 ** -shift >= 2.0 ** -16
    return a, 2.0 ** -shift, shift


# ---------------------------------------------------------------- self-test data (deterministic, public, synthetic)
def selftest_cases():
    """Deterministic synthetic cases.  Values are multiples of 2^-8 so they are exact in sfix(16,31).
    Returns {name: {'values': [...], 'tol': float, 'what': str}} -- the expected outputs the MPC self-test must reveal."""
    rng = random.Random(8128)
    q = lambda: rng.randint(-256, 256) / 256.0
    cases = {}
    z = [q() for _ in range(32)]
    cases["relu"] = dict(inputs=z, values=relu_ref(z), tol=2 ** -14, what="z * (z > 0)")
    H = [[abs(q()) for _ in range(8)] for _ in range(4)]
    H[3] = [0.0] * 8                                             # an all-zero row (nz = 0 branch)
    cases["rows_max_abs"] = dict(inputs=H, values=rows_max_abs_ref(H), tol=2 ** -14, what="max_j |h_ij|")
    cases["l2_normalize_rows"] = dict(inputs=H, values=[x for r in l2_normalize_ref(H) for x in r], tol=4e-3,
                                      what="l2_normalize_rows_v1 (4x8 incl. a zero row)")
    u = [q() * 12 for _ in range(8)]
    cases["softplus"] = dict(inputs=u, values=[softplus_ref(x) for x in u], tol=6e-3, what="softplus_and_sigmoid[0]")
    cases["sigmoid_of_softplus_fn"] = dict(inputs=u, values=[sigmoid_ref(x) for x in u], tol=6e-3,
                                           what="softplus_and_sigmoid[1] = sigma(u)")
    cases["sigmoid_only"] = dict(inputs=u, values=[sigmoid_ref(x) for x in u], tol=6e-3, what="candidate A sigmoid without log")
    ys = [rng.randint(0, 9) for _ in range(10)]
    rs = [1 + rng.randrange(9) for _ in range(10)]
    ys[:10] = list(range(10))                                     # every class once
    cases["onehot"] = dict(inputs=ys, values=[v for y in ys for v in onehot_ref(y)], tol=0.0, what="[label == j]")
    cases["negative_from_offset"] = dict(inputs=[ys, rs], values=[negative_label_ref(y, r) for y, r in zip(ys, rs)], tol=0.0,
                                         what="(y + r) mod 10, secret y and r")
    cases["neg_onehot_baseline"] = dict(inputs=[ys, rs], values=[v for y, r in zip(ys, rs) for v in onehot_ref(negative_label_ref(y, r))],
                                        tol=0.0, what="onehot(negative_from_offset(y, r))")
    cases["neg_onehot_public_shift"] = dict(inputs=[ys, rs], values=[v for y, r in zip(ys, rs) for v in neg_onehot_public_shift_ref(y, r)],
                                            tol=0.0, what="positive one-hot re-indexed by public r; must equal neg_onehot_baseline")
    X = [[q() for _ in range(8)] for _ in range(4)]
    W = [[q() / 4 for _ in range(6)] for _ in range(8)]
    ref = matmul_ref([[FIXED_SCALE * x for x in r] for r in X], W)
    cases["fixed_scale_fold"] = dict(inputs=[X, W], values=[x for r in ref for x in r], tol=3e-3,
                                     what="X (c W) == (c X) W (public c folded into the weights)")
    a, s, shift = weight_update_consts(LR_CANDIDATE, 8)
    dW = [q() * 4 for _ in range(12)]
    Wv = [q() for _ in range(12)]
    cases["weight_update_chain"] = dict(inputs=[Wv, dW, 8], values=[w - (LR_CANDIDATE / 8) * d for w, d in zip(Wv, dW)], tol=2e-4,
                                        what="W - ((dW * A) * 2^-s), lr = 0.03, B = 8")
    g = [[q() for _ in range(8)] for _ in range(4)]
    cases["goodness_dots"] = dict(inputs=g, values=[sum(x * x for x in r) for r in g], tol=2e-3, what="row dot products h.h")
    return cases


# ---------------------------------------------------------------- statistical expectations of the synthetic inputs
def mc_mean_square(fn, n=20000, seed=7):
    """deterministic Monte-Carlo estimate of E[fn(rng)^2] used for sanity-range expectations"""
    rng = random.Random(seed)
    return sum(fn(rng) ** 2 for _ in range(n)) / n


def sanity_ranges():
    """Expected per-element mean-square (q) of each group's synthetic result with a generous band [lo*q, hi*q].
    These are plausibility ranges (non-degenerate, right magnitude), NOT correctness proofs; correctness is the self-test."""
    sq_softplus = mc_mean_square(lambda r: softplus_ref(r.uniform(-3, 3)))
    sq_sigmoid = mc_mean_square(lambda r: sigmoid_ref(r.uniform(-3, 3)))
    ew2 = (0.06 ** 2) / 12.0                                       # E[w^2], w ~ U(-0.03, 0.03)
    return {
        "mean_square": {
            "cmp_gt0": 0.5, "relu": 1 / 6, "mul_elementwise": 1 / 9,
            "matmul_fwd_l1": IMG * (1 / 3) * ew2, "matmul_fwd_l2": C * (1 / 3) * ew2,
            "matmul_bwd_l1": ROWS * (1 / 3) * (0.02 ** 2 / 12), "matmul_bwd_l2": ROWS * (1 / 3) * (0.02 ** 2 / 12),
            "weight_update_l1": ew2, "goodness_dots": ((C / 3) ** 2 + C * (1 / 5 - 1 / 9)) / 4096.0,   # check scaled by 2^-6 (sumsq of raw values overflows sfix(16,31): NaN in the first full run)
            "softplus_sigmoid": sq_softplus, "symba_sigmoid": sq_sigmoid,
            "rows_max_abs": 0.98, "l2norm_train": 1 / C, "l2norm_infer": 1 / C, "fixednorm_fold_w2": ew2 * FIXED_SCALE ** 2,
            "neg_sampler": 285 / 9.0, "neg_from_offset": 28.5, "onehot_pos": 0.1, "neg_onehot_public_shift": 0.1,   # flat 10 x B one-hots: B ones in 10B entries
        },
        "band": (0.5, 2.0),
    }
