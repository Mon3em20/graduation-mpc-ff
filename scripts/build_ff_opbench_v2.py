#!/usr/bin/env python3
"""Generate FF-OPBENCH-v2: ONE ISOLATED MP-SPDZ program per operator group, plus a correctness self-test.

Writes text only (mpc/programs/ff/opbench_v2/*.mpc and ffob_selftest_expected.json).  Never compiles or runs anything.
Helper functions are spliced BYTE-FOR-BYTE from ff_matched.mpc (the program that produced SECURE-FF-MATCHED-v1).

Every group program ffob_<group>.mpc has two compile-time modes (program.args[1]):
    op    : synthetic inputs are generated, the operator under test runs between start_timer(1)/stop_timer(1), a sanity check reveals
            two synthetic scalars of the result;
    null  : IDENTICAL code except that the operator is not executed (the check runs on a same-shaped zero template).
Global (all-party) cost of the operator = Global(op) - Global(null); party-0 cost = timer 1 of the op run (verified against
Processor/Instruction.hpp START/STOP: the timer reports the calling thread's own communication counter delta) and,
independently, Data(op) - Data(null).  See docs/reports/ff_opbench_v2_design.md.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffob_reference as ref  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "mpc" / "programs" / "ff" / "ff_matched.mpc"
OUTDIR = ROOT / "mpc" / "programs" / "ff" / "opbench_v2"


def between(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a)].rstrip() + "\n"


HEADER = '''"""FF-OPBENCH-v2 group program `{name}` (MP-SPDZ v0.4.4, Rep3 Ring, sfix(16,31)) -- GENERATED, do not edit.

NOT a training program.  SYNTHETIC inputs only (sfix.get_random / sint.get_random_bit / jointly-seeded public randomness):
no dataset, no model, no private input bundle, no persistent party-data file is read or written.  Compile with an explicit mode:
    compile.py -M -E ring {name} op      (operator executed)
    compile.py -M -E ring {name} null    (same program, operator NOT executed -- the subtraction baseline)
Group: {name}.  Real-program counterpart: {mapping}
Helpers between the VERBATIM markers are byte-copies from ff_matched.mpc (SHA-256 {src_hash}).
"""
import math
from Compiler.library import print_ln, print_str, start_timer, stop_timer
from Compiler.mpc_math import log_fx, exp2_fx, sqrt

program.unlimited_compilation()
sfix.set_precision(16, 31)
print_float_precision(7)

MODE = program.args[1] if len(program.args) > 1 else 'op'
assert MODE in ('op', 'null'), 'mode must be op or null'
GROUP = '{name}'

LOG2E = math.log(math.e, 2)
C = {C}                  # hidden width
THETA = {THETA}
IMG_PIXELS = {IMG}
B = {B}                  # batch
ROWS = 2 * B             # positive + negative rows
CAND_ROWS = {CAND}       # one inference chunk: 10 candidates x 50 samples
FIXED_SCALE = {FIXED}    # c = 1/sqrt(theta), public
N = ROWS * C             # activations of one layer-batch

# ===== VERBATIM from ff_matched.mpc =====
'''

SIGMOID_ONLY = '''

def sigmoid_only(u):
    """CANDIDATE A (not in ff_matched.mpc): sigma(u) for secret u, same stable form as softplus_and_sigmoid but WITHOUT log."""
    pos = u > 0
    a = pos.if_else(u, -u)
    e = exp2_fx(-a * LOG2E, True)
    inv = 1 / (1 + e)
    return pos.if_else(inv, e * inv)


def neg_onehot_public_shift(OH, R, n):
    """CANDIDATE C (not in ff_matched.mpc): negative one-hot = positive one-hot re-indexed by the PUBLIC per-row offset R[i] in 1..9:
    out[i][j] = OH[i][(j - R[i]) mod 10]  <=>  label_neg = (y + R[i]) mod 10.  Only public-address loads/stores: no communication."""
    OUT = sint.Matrix(n, 10)
    for i in range(n):
        r = R[i]
        for j in range(10):
            idx = j - r
            idx = idx + 10 * (idx < 0)
            OUT[i][j] = OH[i][idx]
    return OUT
'''

COMMON_TAIL = '''
# ===== end VERBATIM =====
'''

# ----------------------------------------------------------------------------------------------------------------------
# group definitions: setup code (untimed, both modes), op code (timed, op mode only) assigning RES, result type/length
# ----------------------------------------------------------------------------------------------------------------------
GROUPS = {
    "cmp_gt0": dict(
        mapping="`z > 0` ReLU mask in train_layer()/affine_relu() (N = 256x128 comparisons)",
        kind="sint", n="N",
        setup="z = sfix.get_random(-1, 1, size=N)",
        op="RES = (z > 0)"),
    "relu": dict(
        mapping="`z * (z > 0)` strict ReLU in train_layer()/affine_relu()",
        kind="sfix", n="N",
        setup="z = sfix.get_random(-1, 1, size=N)",
        op="RES = z * (z > 0)"),
    "mul_elementwise": dict(
        mapping="secret x secret element-wise product, e.g. dZ = H * coef (train_layer)",
        kind="sfix", n="N",
        setup="z = sfix.get_random(-1, 1, size=N)\nz2 = sfix.get_random(-1, 1, size=N)",
        op="RES = z * z2"),
    "matmul_fwd_l1": dict(
        mapping="layer-1 forward `X.direct_mul(W)` 256x784 . 784x128 (train_layer, affine_relu)",
        kind="sfix", n="N",
        setup="X = sfix.Matrix(ROWS, IMG_PIXELS)\nX.assign_vector(sfix.get_random(0, 1, size=ROWS * IMG_PIXELS))\n"
              "W = sfix.Matrix(IMG_PIXELS, C)\nW.assign_vector(sfix.get_random(-0.03, 0.03, size=IMG_PIXELS * C))",
        op="RES = X.direct_mul(W).get_vector()"),
    "matmul_fwd_l2": dict(
        mapping="layer-2 forward 256x128 . 128x128",
        kind="sfix", n="ROWS * C",
        setup="X = sfix.Matrix(ROWS, C)\nX.assign_vector(sfix.get_random(0, 1, size=N))\n"
              "W = sfix.Matrix(C, C)\nW.assign_vector(sfix.get_random(-0.03, 0.03, size=C * C))",
        op="RES = X.direct_mul(W).get_vector()"),
    "matmul_bwd_l1": dict(
        mapping="layer-1 gradient `X.direct_trans_mul(dZ)` 784x256 . 256x128",
        kind="sfix", n="IMG_PIXELS * C",
        setup="X = sfix.Matrix(ROWS, IMG_PIXELS)\nX.assign_vector(sfix.get_random(0, 1, size=ROWS * IMG_PIXELS))\n"
              "dZ = sfix.Matrix(ROWS, C)\ndZ.assign_vector(sfix.get_random(-0.01, 0.01, size=N))",
        op="RES = X.direct_trans_mul(dZ).get_vector()"),
    "matmul_bwd_l2": dict(
        mapping="layer-2 gradient 128x256 . 256x128",
        kind="sfix", n="C * C",
        setup="X = sfix.Matrix(ROWS, C)\nX.assign_vector(sfix.get_random(0, 1, size=N))\n"
              "dZ = sfix.Matrix(ROWS, C)\ndZ.assign_vector(sfix.get_random(-0.01, 0.01, size=N))",
        op="RES = X.direct_trans_mul(dZ).get_vector()"),
    "weight_update_l1": dict(
        mapping="`W - (dW*A_FIX)*S_FIX` two public-constant products per layer-1 weight (train_layer); constants for lr = 0.03, B = 128",
        kind="sfix", n="IMG_PIXELS * C",
        setup="A_FIX, S_FIX = cfix({A}), cfix({S})\nW = sfix.Matrix(IMG_PIXELS, C)\n"
              "W.assign_vector(sfix.get_random(-0.03, 0.03, size=IMG_PIXELS * C))\n"
              "dW = sfix.Matrix(IMG_PIXELS, C)\ndW.assign_vector(sfix.get_random(-1, 1, size=IMG_PIXELS * C))",
        op="RES = W.get_vector() - (dW.get_vector() * A_FIX) * S_FIX"),
    "goodness_dots": dict(
        mapping="goodness `h.dot(h)` per row (train_layer, evaluate)",
        kind="sfix", n="ROWS",
        setup="H = sfix.Matrix(ROWS, C)\nH.assign_vector(sfix.get_random(0, 1, size=N))",
        op="G = sfix.Array(ROWS)\nfor i in range(ROWS):\n    h = H.get_vector(i * C, C)\n    G[i] = h.dot(h)\nRES = G.get_vector()",
        check_scale=-6),
    "softplus_sigmoid": dict(
        mapping="baseline `softplus_and_sigmoid(U)` on ROWS = 256 values (train_layer loss + gradient)",
        kind="sfix", n="ROWS",
        setup="u = sfix.get_random(-3, 3, size=ROWS)",
        op="RES = softplus_and_sigmoid(u)[0]"),
    "symba_sigmoid": dict(
        mapping="CANDIDATE A: SymBa pairwise sigmoid on B = 128 pair margins (replaces the 256 softplus+sigmoid values; no log)",
        kind="sfix", n="B",
        setup="u = sfix.get_random(-3, 3, size=B)",
        op="RES = sigmoid_only(u)"),
    "rows_max_abs": dict(
        mapping="`rows_max_abs(H, 256, 128)` inside l2_normalize_rows_v1 (|.| select + 127-comparison max tree)",
        kind="sfix", n="ROWS",
        setup="H = sfix.Matrix(ROWS, C)\nH.assign_vector(sfix.get_random(0, 1, size=N))",
        op="RES = rows_max_abs(H, ROWS, C)"),
    "l2norm_train": dict(
        mapping="`l2_normalize_rows_v1(H1, 256, 128)` between the layers in layer-2 training (removed by Fixed Normalization)",
        kind="sfix", n="N",
        setup="H = sfix.Matrix(ROWS, C)\nH.assign_vector(sfix.get_random(0, 1, size=N))",
        op="RES = l2_normalize_rows_v1(H, ROWS, C).get_vector()"),
    "l2norm_infer": dict(
        mapping="`l2_normalize_rows_v1(H1, 500, 128)` inside evaluate() (one inference chunk; removed by Fixed Normalization)",
        kind="sfix", n="CAND_ROWS * C",
        setup="H = sfix.Matrix(CAND_ROWS, C)\nH.assign_vector(sfix.get_random(0, 1, size=CAND_ROWS * C))",
        op="RES = l2_normalize_rows_v1(H, CAND_ROWS, C).get_vector()"),
    "fixednorm_fold_w2": dict(
        mapping="CANDIDATE B one-off: `W2.assign_vector(W2.get_vector() * cfix(FIXED_SCALE))` (once per run, not per batch)",
        kind="sfix", n="C * C",
        setup="W2 = sfix.Matrix(C, C)\nW2.assign_vector(sfix.get_random(-0.03, 0.03, size=C * C))",
        op="RES = W2.get_vector() * cfix(FIXED_SCALE)"),
    "neg_sampler": dict(
        mapping="`secure_offsets(128)`: secret offsets in 1..9 by 10-try rejection sampling from secret bits (train_batch); baseline",
        kind="sint", n="B",
        setup="pass",
        op="RES = secure_offsets(B)[0]"),
    "neg_from_offset": dict(
        mapping="`negative_from_offset(y, r, 128)` secret (y + r) mod 10 (train_batch); baseline",
        kind="sint", n="B",
        setup="y = sint(regint.get_random(32, size=B) % 10)\nr = sint(1 + regint.get_random(32, size=B) % 9)",
        op="RES = negative_from_offset(y, r, B)"),
    "onehot_pos": dict(
        mapping="`onehot(y)` 10 equality tests per label, B = 128 labels (the baseline does this twice per batch: positive and negative)",
        kind="sint", n="10 * B",
        setup="y = sint(regint.get_random(32, size=B) % 10)",
        op="OH = onehot(y)\nRES = OH[0].concat(OH[1:]) if hasattr(OH[0], 'concat') else None\nassert RES is not None"),
    "neg_onehot_public_shift": dict(
        mapping="CANDIDATE C: negative one-hot = positive one-hot re-indexed by a PUBLIC per-row offset (replaces sampler + negative_from_offset + 2nd onehot)",
        kind="sint", n="10 * B",
        setup="y = sint(regint.get_random(32, size=B) % 10)\nOHL = onehot(y)\nOH = sint.Matrix(B, 10)\n"
              "for j in range(10):\n    OH.set_column(j, OHL[j])\n"
              "R = regint.Array(B)\nR.assign(1 + regint.get_random(32, size=B) % 9)",
        op="RES = neg_onehot_public_shift(OH, R, B).get_vector()"),
}

# composite forward passes: baseline vs Fixed Normalization (the actual per-batch / per-chunk difference)
COMPOSITES = {
    "fwd_l2_train_baseline": dict(
        mapping="layer-2 training forward in train_batch: affine_relu(L1) -> l2_normalize_rows_v1 -> affine_relu(L2) -> goodness (ff_matched.mpc)",
        kind="sfix", n="ROWS",
        setup="X1 = sfix.Matrix(ROWS, IMG_PIXELS)\nX1.assign_vector(sfix.get_random(0, 1, size=ROWS * IMG_PIXELS))\n"
              "W1 = sfix.Matrix(IMG_PIXELS, C)\nW1.assign_vector(sfix.get_random(-0.03, 0.03, size=IMG_PIXELS * C))\n"
              "b1 = sfix.Array(C)\nb1.assign_vector(sfix.get_random(-0.03, 0.03, size=C))\n"
              "W2 = sfix.Matrix(C, C)\nW2.assign_vector(sfix.get_random(-0.03, 0.03, size=C * C))\n"
              "b2 = sfix.Array(C)\nb2.assign_vector(sfix.get_random(-0.03, 0.03, size=C))",
        op="H1 = affine_relu(X1, W1, b1, ROWS, C)\nX2 = l2_normalize_rows_v1(H1, ROWS, C)\nH2 = affine_relu(X2, W2, b2, ROWS, C)\n"
           "G = sfix.Array(ROWS)\nfor i in range(ROWS):\n    h = H2.get_vector(i * C, C)\n    G[i] = h.dot(h)\nRES = G.get_vector()"),
    "fwd_l2_train_fixednorm": dict(
        mapping="CANDIDATE B: same forward with X2 = H1 (public scale already folded into W2, see ff_codesign_fixednorm.mpc)",
        kind="sfix", n="ROWS",
        setup="X1 = sfix.Matrix(ROWS, IMG_PIXELS)\nX1.assign_vector(sfix.get_random(0, 1, size=ROWS * IMG_PIXELS))\n"
              "W1 = sfix.Matrix(IMG_PIXELS, C)\nW1.assign_vector(sfix.get_random(-0.03, 0.03, size=IMG_PIXELS * C))\n"
              "b1 = sfix.Array(C)\nb1.assign_vector(sfix.get_random(-0.03, 0.03, size=C))\n"
              "W2 = sfix.Matrix(C, C)\nW2.assign_vector(sfix.get_random(-0.03, 0.03, size=C * C))\n"
              "b2 = sfix.Array(C)\nb2.assign_vector(sfix.get_random(-0.03, 0.03, size=C))",
        op="H1 = affine_relu(X1, W1, b1, ROWS, C)\nX2 = H1\nH2 = affine_relu(X2, W2, b2, ROWS, C)\n"
           "G = sfix.Array(ROWS)\nfor i in range(ROWS):\n    h = H2.get_vector(i * C, C)\n    G[i] = h.dot(h)\nRES = G.get_vector()"),
    "fwd_l2_infer_baseline": dict(
        mapping="evaluate(): affine_relu(L1) -> l2_normalize_rows_v1 -> affine_relu(L2) -> g1 + g2 on one 500-row chunk (ff_matched.mpc)",
        kind="sfix", n="CAND_ROWS",
        setup="X = sfix.Matrix(CAND_ROWS, IMG_PIXELS)\nX.assign_vector(sfix.get_random(0, 1, size=CAND_ROWS * IMG_PIXELS))\n"
              "W1 = sfix.Matrix(IMG_PIXELS, C)\nW1.assign_vector(sfix.get_random(-0.03, 0.03, size=IMG_PIXELS * C))\n"
              "b1 = sfix.Array(C)\nb1.assign_vector(sfix.get_random(-0.03, 0.03, size=C))\n"
              "W2 = sfix.Matrix(C, C)\nW2.assign_vector(sfix.get_random(-0.03, 0.03, size=C * C))\n"
              "b2 = sfix.Array(C)\nb2.assign_vector(sfix.get_random(-0.03, 0.03, size=C))",
        op="H1 = affine_relu(X, W1, b1, CAND_ROWS, C)\nN1 = l2_normalize_rows_v1(H1, CAND_ROWS, C)\nH2 = affine_relu(N1, W2, b2, CAND_ROWS, C)\n"
           "S = sfix.Array(CAND_ROWS)\nfor i in range(CAND_ROWS):\n    h1 = H1.get_vector(i * C, C)\n    h2 = H2.get_vector(i * C, C)\n"
           "    S[i] = h1.dot(h1) + h2.dot(h2)\nRES = S.get_vector()"),
    "fwd_l2_infer_fixednorm": dict(
        mapping="CANDIDATE B: evaluate() with N1 = H1",
        kind="sfix", n="CAND_ROWS",
        setup="X = sfix.Matrix(CAND_ROWS, IMG_PIXELS)\nX.assign_vector(sfix.get_random(0, 1, size=CAND_ROWS * IMG_PIXELS))\n"
              "W1 = sfix.Matrix(IMG_PIXELS, C)\nW1.assign_vector(sfix.get_random(-0.03, 0.03, size=IMG_PIXELS * C))\n"
              "b1 = sfix.Array(C)\nb1.assign_vector(sfix.get_random(-0.03, 0.03, size=C))\n"
              "W2 = sfix.Matrix(C, C)\nW2.assign_vector(sfix.get_random(-0.03, 0.03, size=C * C))\n"
              "b2 = sfix.Array(C)\nb2.assign_vector(sfix.get_random(-0.03, 0.03, size=C))",
        op="H1 = affine_relu(X, W1, b1, CAND_ROWS, C)\nN1 = H1\nH2 = affine_relu(N1, W2, b2, CAND_ROWS, C)\n"
           "S = sfix.Array(CAND_ROWS)\nfor i in range(CAND_ROWS):\n    h1 = H1.get_vector(i * C, C)\n    h2 = H2.get_vector(i * C, C)\n"
           "    S[i] = h1.dot(h1) + h2.dot(h2)\nRES = S.get_vector()"),
}
for _k, _v in COMPOSITES.items():
    GROUPS[_k] = _v

# onehot_pos: build the flat result without an unsupported `concat`
GROUPS["onehot_pos"]["op"] = ("OH = onehot(y)\nOHF = sint.Array(10 * B)\n"
                              "for j in range(10):\n    OHF.assign_vector(OH[j], j * B)\nRES = OHF.get_vector()")

SANITY_KEY = {  # group -> key in ffob_reference.sanity_ranges()['mean_square']
    "cmp_gt0": "cmp_gt0", "relu": "relu", "mul_elementwise": "mul_elementwise", "matmul_fwd_l1": "matmul_fwd_l1",
    "matmul_fwd_l2": "matmul_fwd_l2", "matmul_bwd_l1": "matmul_bwd_l1", "matmul_bwd_l2": "matmul_bwd_l2",
    "weight_update_l1": "weight_update_l1", "goodness_dots": "goodness_dots", "softplus_sigmoid": "softplus_sigmoid",
    "symba_sigmoid": "symba_sigmoid", "rows_max_abs": "rows_max_abs", "l2norm_train": "l2norm_train",
    "l2norm_infer": "l2norm_infer", "fixednorm_fold_w2": "fixednorm_fold_w2", "neg_sampler": "neg_sampler",
    "neg_from_offset": "neg_from_offset", "onehot_pos": "onehot_pos", "neg_onehot_public_shift": "neg_onehot_public_shift",
}

BODY = '''
{setup}

if MODE == 'op':
    print_ln('FFOB.config group={name} mode=op')
    start_timer(1)
{op_indented}
    stop_timer(1)
else:
    print_ln('FFOB.config group={name} mode=null')
    RES = {template}

# ---- sanity check on the synthetic result: identical shape/cost in both modes; two scalars are opened ----
RV = RES if not hasattr(RES, 'get_vector') else RES.get_vector()
{scale}{sumsq}
print_ln('FFOB.check group={name} mode=' + MODE + ' n=%s sum=%s sumsq=%s', {n}, RV.sum().reveal(), SQ.reveal())
print_ln('FFOB.done group={name} mode=' + MODE)
'''


def build_group(name, g, src_hash, helpers, extra):
    a, s, _ = ref.weight_update_consts(ref.LR_CANDIDATE, ref.B)
    head = HEADER.format(name=name, mapping=g["mapping"], src_hash=src_hash, C=ref.C, THETA=ref.THETA, IMG=ref.IMG, B=ref.B,
                         CAND=ref.CAND, FIXED=repr(ref.FIXED_SCALE))
    setup = g["setup"].replace("{A}", repr(a)).replace("{S}", repr(s))
    template = "sfix.Array(%s).get_vector()" if g["kind"] == "sfix" else "sint.Array(%s).get_vector()"
    template = template % g["n"]
    sumsq = "SQ = RV.dot(RV)" if g["kind"] == "sfix" else "SQ = (RV * RV).sum()"
    op_indented = "\n".join("    " + ln for ln in g["op"].splitlines())
    cs = g.get("check_scale")
    # values near 43 squared overflow sfix(16,31) (|x| < 2^15): the check, not the operator, is scaled by 2^cs in BOTH modes
    scale = f"RV = RV * cfix({2.0 ** cs!r})   # check-only scaling (sum of squares would overflow sfix(16,31)); identical in both modes\n" if cs else ""
    body = BODY.format(scale=scale, setup=setup, name=name, op_indented=op_indented, template=template, n=g["n"], sumsq=sumsq)
    # n is a compile-time python expression -> make it a literal in the message
    return head + helpers + extra + COMMON_TAIL + body


SELFTEST_HEAD = '''"""FF-OPBENCH-v2 correctness self-test -- GENERATED, do not edit.  SYNTHETIC, PUBLIC, deterministic inputs only (no dataset,
no private bundle, no persistent party data).  Inputs are public constants secret-shared by the program; each operator's output is
revealed (it is synthetic and public by construction) and compared OFFLINE against pure-Python references
(results ffob_selftest_expected.json) by scripts/ffob_parse_log.py.  Compile: compile.py -M -E ring ffob_selftest
"""
import math
from Compiler.library import print_ln, print_str
from Compiler.mpc_math import log_fx, exp2_fx, sqrt

program.unlimited_compilation()
sfix.set_precision(16, 31)
print_float_precision(7)

LOG2E = math.log(math.e, 2)
C = 8
THETA = 2.0
FIXED_SCALE = {FIXED}

# ===== VERBATIM from ff_matched.mpc =====
'''

SELFTEST_BODY = '''
# ===== end VERBATIM =====


def report(name, vec, n):
    print_str('FFOB.st name=%s values' % name)
    for i in range(n):
        print_str(' %s', vec[i].reveal())
    print_ln('')


def sfix_array(values):
    A = sfix.Array(len(values))
    A.assign(values)
    return A


def sfix_matrix(rows):
    M = sfix.Matrix(len(rows), len(rows[0]))
    for i, r in enumerate(rows):
        M[i].assign(r)
    return M


{cases}
print_ln('FFOB.st_done')
'''


def selftest_source(src_hash, helpers, extra):
    cs = ref.selftest_cases()
    a, s, shift = ref.weight_update_consts(ref.LR_CANDIDATE, 8)
    L = []
    z = cs["relu"]["inputs"]
    L.append(f"z = sfix_array({z!r})\nreport('relu', (z.get_vector() * (z.get_vector() > 0)), {len(z)})")
    H = cs["rows_max_abs"]["inputs"]
    L.append(f"H = sfix_matrix({H!r})\nreport('rows_max_abs', rows_max_abs(H, 4, 8), 4)")
    L.append("NH = l2_normalize_rows_v1(H, 4, 8).get_vector()\nreport('l2_normalize_rows', NH, 32)")
    u = cs["softplus"]["inputs"]
    L.append(f"u = sfix_array({u!r}).get_vector()\nsp, sg = softplus_and_sigmoid(u)\nreport('softplus', sp, 8)\n"
             f"report('sigmoid_of_softplus_fn', sg, 8)\nreport('sigmoid_only', sigmoid_only(u), 8)")
    ys = cs["onehot"]["inputs"]
    rs = cs["negative_from_offset"]["inputs"][1]
    L.append(f"y = sint.Array(10)\ny.assign({ys!r})\nr = sint.Array(10)\nr.assign({rs!r})\n"
             "OHL = onehot(y.get_vector())\nOHF = sint.Array(100)\nfor j in range(10):\n    for i in range(10):\n        OHF[i * 10 + j] = OHL[j][i]\n"
             "report('onehot', OHF, 100)")
    L.append("yneg = negative_from_offset(y.get_vector(), r.get_vector(), 10)\nreport('negative_from_offset', yneg, 10)\n"
             "NL = onehot(yneg)\nNF = sint.Array(100)\nfor j in range(10):\n    for i in range(10):\n        NF[i * 10 + j] = NL[j][i]\n"
             "report('neg_onehot_baseline', NF, 100)")
    L.append("OH = sint.Matrix(10, 10)\nfor j in range(10):\n    OH.set_column(j, OHL[j])\nR = regint.Array(10)\n"
             f"R.assign({rs!r})\nPS = neg_onehot_public_shift(OH, R, 10)\nreport('neg_onehot_public_shift', PS.get_vector(), 100)")
    X, W = cs["fixed_scale_fold"]["inputs"]
    L.append(f"X = sfix_matrix({X!r})\nW = sfix_matrix({W!r})\nWs = sfix.Matrix(8, 6)\n"
             "Ws.assign_vector(W.get_vector() * cfix(FIXED_SCALE))\nreport('fixed_scale_fold', X.direct_mul(Ws).get_vector(), 24)")
    Wv, dW, _b = cs["weight_update_chain"]["inputs"]
    L.append(f"A_FIX, S_FIX = cfix({a!r}), cfix({s!r})\nWu = sfix_array({Wv!r}).get_vector()\ndWu = sfix_array({dW!r}).get_vector()\n"
             "report('weight_update_chain', Wu - (dWu * A_FIX) * S_FIX, 12)")
    g = cs["goodness_dots"]["inputs"]
    L.append(f"G = sfix_matrix({g!r})\nGD = sfix.Array(4)\nfor i in range(4):\n    h = G.get_vector(i * 8, 8)\n    GD[i] = h.dot(h)\nreport('goodness_dots', GD, 4)")
    return (SELFTEST_HEAD.format(FIXED=repr(ref.FIXED_SCALE)) + helpers + extra
            + SELFTEST_BODY.format(cases="\n".join(L)))


def build_all():
    text = SRC.read_text()
    src_hash = hashlib.sha256(SRC.read_bytes()).hexdigest()
    helpers = (between(text, "def rsqrt_newton(s):", "def load_model():") + "\n"
               + between(text, "def affine_relu(", "# ------") + "\n"
               + between(text, "N_BITS, TRIES = 8, 10", "def embed_row("))
    files = {}
    for name, g in GROUPS.items():
        files[f"ffob_{name}.mpc"] = build_group(name, g, src_hash, helpers, SIGMOID_ONLY)
    files["ffob_selftest.mpc"] = selftest_source(src_hash, helpers, SIGMOID_ONLY)
    cs = ref.selftest_cases()
    exp = {k: dict(values=v["values"], tol=v["tol"], what=v["what"]) for k, v in cs.items()}
    rng = ref.sanity_ranges()
    n_of = {"N": ref.ROWS * ref.C, "ROWS": ref.ROWS, "B": ref.B}
    sanity = {"band": rng["band"], "mean_square": rng["mean_square"]}
    files["ffob_selftest_expected.json"] = json.dumps({"selftest": exp, "sanity": sanity,
                                                       "groups": {k: dict(n=g["n"], kind=g["kind"], mapping=g["mapping"],
                                                                         sanity_key=SANITY_KEY.get(k)) for k, g in GROUPS.items()}},
                                                      indent=1, sort_keys=True) + "\n"
    return files


if __name__ == "__main__":
    files = build_all()
    if "--check" in sys.argv:
        ok = all((OUTDIR / n).exists() and (OUTDIR / n).read_text() == t for n, t in files.items())
        sys.exit(0 if ok else 1)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (OUTDIR / n).write_text(t)
    print(f"wrote {len(files)} files to {OUTDIR}")
