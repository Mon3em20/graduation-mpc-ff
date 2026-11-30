"""Independent plaintext reference for the Secure FF Tiny prototype.

Pure Python (no numpy/torch/MP-SPDZ imports) so it cannot share code with the
MPC program.  Three layers of evidence are produced from the SAME fixture:

1. ``float_reference``  - IEEE double precision; the ground truth.
2. ``fixed_reference``  - a *quantization emulator* for sfix(16,31): every stored
   value is rounded to a multiple of 2**-16, every dot product is truncated once
   (as the MPC program does), and the secure exp/log/sqrt/division are modelled
   as exact functions followed by quantization.  Round-to-nearest stands in for
   MP-SPDZ's probabilistic truncation (which is unbiased but random, +/-1 ulp),
   and the real approximation error of the secure exp/log/sqrt/div is NOT
   modelled - it is measured separately from real MPC runs.  The emulator is
   therefore NOT a substitute for actual secure execution.
3. ``finite_difference_gradients`` - central differences of the exact loss, used
   to check the analytical gradients.

Algorithm mirrors src/baselines/ff.py::train_layer_epoch:
    z = x W + b ; h = relu(z) ; g = sum_j h_j^2          (pre-normalization)
    L = mean(softplus(theta - g_pos)) + mean(softplus(g_neg - theta))
    SGD on the layer only; previous layers frozen; h / max(||h||, 1e-6) forwarded.
"""
import json
import math

# --------------------------------------------------------------------------
# Fixture (dyadic rationals => exactly representable in sfix(16,31)).
# --------------------------------------------------------------------------
FIXTURE = {
    "experiment_id": "SECURE-FF-TINY-v1",
    "architecture": [2, 3, 2],
    "batch_size": 2,
    "threshold": 2.0,
    "learning_rate": 0.05,
    "updates_per_layer": 2,
    "epsilon": 1e-6,
    # Party 0 owns the model; party 1 owns the positive batch; party 2 owns
    # the negative batch.  Weights are stored [input, output] like the BP
    # matrix programs.
    "W1": [[1.0, -1.0, 0.5], [0.5, 1.5, -1.0]],
    "b1": [0.5, 0.5, 0.25],
    "W2": [[1.0, -0.5], [0.5, 1.0], [-1.0, 0.5]],
    "b2": [0.25, -0.25],
    "x_pos": [[1.0, 0.5], [0.5, 1.5]],
    "x_neg": [[-0.5, 0.5], [0.5, 0.0]],
}

# Component-test fixture (secret inputs of `ff_tiny components`): party 0 owns
# the ReLU vector, party 1 the softplus/sigmoid grid, party 2 the L2 rows.
COMPONENT_FIXTURE = {
    "relu_in": [-1.5, -0.0625, -0.0, 0.0, 0.0625, 0.5, 2.5, 7.0],
    "softplus_in": [-16.0, -12.0, -8.0, -4.0, -2.0, -1.0, -0.5, -0.0625, 0.0,
                    0.0625, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0],
    "norm_in": [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.5, 0.0, 0.0],
                [0.0625, 0.0625, 0.125], [12.0, 16.0, 0.0], [1.5, 0.0, 2.0]],
}

ULP = 2.0 ** -16  # sfix(16,31) resolution
EPS = 1e-6        # F.normalize eps in src/baselines/ff.py::normalized


# --------------------------------------------------------------------------
# Small linear-algebra helpers (lists of lists).
# --------------------------------------------------------------------------
def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b)))
             for j in range(len(b[0]))] for i in range(len(a))]


def transpose(a):
    return [list(col) for col in zip(*a)]


def add_bias(z, b):
    return [[v + b[j] for j, v in enumerate(row)] for row in z]


def relu(z):
    return [[v if v > 0 else 0.0 for v in row] for row in z]


def relu_mask(z):
    """PyTorch relu gradient: strictly positive pre-activation (0 at z == 0)."""
    return [[1.0 if v > 0 else 0.0 for v in row] for row in z]


def goodness(h):
    return [sum(v * v for v in row) for row in h]


def softplus(x):
    """Numerically stable log(1 + exp(x))."""
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def l2_normalize(h, eps=EPS):
    """h / max(||h||_2, eps) per row, as F.normalize(p=2, dim=1, eps=eps)."""
    out = []
    for row in h:
        norm = math.sqrt(sum(v * v for v in row))
        denom = max(norm, eps)
        out.append([v / denom for v in row])
    return out


# --------------------------------------------------------------------------
# Float (double precision) reference
# --------------------------------------------------------------------------
def layer_forward(x, W, b):
    z = add_bias(matmul(x, W), b)
    h = relu(z)
    return z, h


def local_loss(x_pos, x_neg, W, b, theta):
    _, hp = layer_forward(x_pos, W, b)
    _, hn = layer_forward(x_neg, W, b)
    gp, gn = goodness(hp), goodness(hn)
    batch = len(x_pos)
    return (sum(softplus(theta - g) for g in gp) / batch
            + sum(softplus(g - theta) for g in gn) / batch)


def layer_step(x_pos, x_neg, W, b, theta, lr):
    """One local FF SGD step.  Returns a dict with every intermediate."""
    batch = len(x_pos)
    zp, hp = layer_forward(x_pos, W, b)
    zn, hn = layer_forward(x_neg, W, b)
    gp, gn = goodness(hp), goodness(hn)
    loss_pos = [softplus(theta - g) for g in gp]
    loss_neg = [softplus(g - theta) for g in gn]
    loss = sum(loss_pos) / batch + sum(loss_neg) / batch
    # dL/dg: -sigmoid(theta-g+)/B and +sigmoid(g- - theta)/B
    coef_pos = [-sigmoid(theta - g) / batch for g in gp]
    coef_neg = [sigmoid(g - theta) / batch for g in gn]
    # dg/dz_j = 2 h_j * 1[z_j > 0]  (h_j already 0 where z_j <= 0)
    mp, mn = relu_mask(zp), relu_mask(zn)
    dzp = [[coef_pos[i] * 2.0 * hp[i][j] * mp[i][j] for j in range(len(hp[0]))]
           for i in range(batch)]
    dzn = [[coef_neg[i] * 2.0 * hn[i][j] * mn[i][j] for j in range(len(hn[0]))]
           for i in range(batch)]
    dW_pos = matmul(transpose(x_pos), dzp)
    dW_neg = matmul(transpose(x_neg), dzn)
    dW = [[dW_pos[i][j] + dW_neg[i][j] for j in range(len(dW_pos[0]))]
          for i in range(len(dW_pos))]
    db = [sum(dzp[i][j] for i in range(batch)) + sum(dzn[i][j] for i in range(batch))
          for j in range(len(dzp[0]))]
    new_W = [[W[i][j] - lr * dW[i][j] for j in range(len(W[0]))] for i in range(len(W))]
    new_b = [b[j] - lr * db[j] for j in range(len(b))]
    return {
        "z_pos": zp, "z_neg": zn, "h_pos": hp, "h_neg": hn,
        "g_pos": gp, "g_neg": gn, "loss_pos": loss_pos, "loss_neg": loss_neg,
        "loss": loss, "coef_pos": coef_pos, "coef_neg": coef_neg,
        "dW": dW, "db": db, "W": new_W, "b": new_b,
        # Stacked views (positives first) matching the MPC row layout.
        "z": zp + zn, "h": hp + hn, "g": gp + gn,
        "u": [theta - g for g in gp] + [g - theta for g in gn],
        "softplus": loss_pos + loss_neg,
        "sigmoid": [sigmoid(theta - g) for g in gp] + [sigmoid(g - theta) for g in gn],
        "dz": dzp + dzn,
    }


def float_reference(fixture=FIXTURE):
    """Full layer-wise training + inference diagnostics in double precision."""
    theta, lr = fixture["threshold"], fixture["learning_rate"]
    steps = fixture["updates_per_layer"]
    params = [(fixture["W1"], fixture["b1"]), (fixture["W2"], fixture["b2"])]
    x_pos, x_neg = fixture["x_pos"], fixture["x_neg"]
    result = {"layers": [], "initial": [(W, b) for W, b in params]}
    in_pos, in_neg = x_pos, x_neg
    trained = []
    for layer, (W, b) in enumerate(params):
        updates = []
        for _ in range(steps):
            step = layer_step(in_pos, in_neg, W, b, theta, lr)
            W, b = step["W"], step["b"]
            updates.append(step)
        trained.append((W, b))
        # Freeze: forward with the final layer-l parameters, normalise.
        _, hp = layer_forward(in_pos, W, b)
        _, hn = layer_forward(in_neg, W, b)
        n_pos, n_neg = l2_normalize(hp), l2_normalize(hn)
        result["layers"].append({
            "updates": updates, "final_h_pos": hp, "final_h_neg": hn,
            "g_pos_final": goodness(hp), "g_neg_final": goodness(hn),
            "norm_pos": n_pos, "norm_neg": n_neg,
            "final_h": hp + hn, "final_g": goodness(hp) + goodness(hn),
            "norm": n_pos + n_neg,
        })
        in_pos, in_neg = n_pos, n_neg
    result["final"] = trained
    result["inference"] = inference(x_pos, x_neg, trained)
    return result


def inference(x_pos, x_neg, trained):
    """Two-candidate toy inference: score = sum of per-layer goodness.

    The candidate with the larger summed goodness is chosen.  This mirrors the
    *all-layers* scoring of FF.candidate_scores but over two synthetic
    candidates instead of ten MNIST label candidates.
    """
    scores = []
    for x in (x_pos, x_neg):
        total = [0.0] * len(x)
        inp = x
        for W, b in trained:
            _, h = layer_forward(inp, W, b)
            total = [t + g for t, g in zip(total, goodness(h))]
            inp = l2_normalize(h)
        scores.append(total)
    return {"score_pos": scores[0], "score_neg": scores[1],
            "pos_wins": [int(p > n) for p, n in zip(scores[0], scores[1])]}


# --------------------------------------------------------------------------
# Finite-difference gradient check
# --------------------------------------------------------------------------
def finite_difference_gradients(x_pos, x_neg, W, b, theta, h=1e-6):
    """Central-difference gradient of local_loss wrt W and b."""
    def loss(W_, b_):
        return local_loss(x_pos, x_neg, W_, b_, theta)

    dW = [[0.0] * len(W[0]) for _ in W]
    for i in range(len(W)):
        for j in range(len(W[0])):
            Wp = [row[:] for row in W]
            Wm = [row[:] for row in W]
            Wp[i][j] += h
            Wm[i][j] -= h
            dW[i][j] = (loss(Wp, b) - loss(Wm, b)) / (2 * h)
    db = []
    for j in range(len(b)):
        bp, bm = b[:], b[:]
        bp[j] += h
        bm[j] -= h
        db.append((loss(W, bp) - loss(W, bm)) / (2 * h))
    return dW, db


# --------------------------------------------------------------------------
# sfix(16,31) quantization emulator
# --------------------------------------------------------------------------
def q(x):
    """Round to the nearest sfix(16,31) value (multiple of 2**-16)."""
    return round(x / ULP) * ULP


def qm(m):
    return [[q(v) for v in row] for row in m]


def qv(v):
    return [q(x) for x in v]


def fx_matmul(a, b):
    """Dot products accumulated exactly, truncated once per output element
    (matches Matrix.direct_mul / direct_trans_mul(reduce=False).reduce_after_mul)."""
    return [[q(sum(a[i][k] * b[k][j] for k in range(len(b))))
             for j in range(len(b[0]))] for i in range(len(a))]


def fx_layer_step(x_pos, x_neg, W, b, theta, lr):
    """Emulates the MPC layer update: positive and negative rows are stacked
    (positives first) so forward and X^T dZ are single matrix products with
    ONE truncation per output element."""
    batch = len(x_pos)
    inv_b = 1.0 / batch  # 1/2 exactly representable
    x_all = x_pos + x_neg
    z_all = [[q(v + b[j]) for j, v in enumerate(row)] for row in fx_matmul(x_all, W)]
    h_all = relu(z_all)
    g_all = [q(sum(v * v for v in row)) for row in h_all]   # one truncation per dot
    u = [q(theta - g) for g in g_all[:batch]] + [q(g - theta) for g in g_all[batch:]]
    sp = [q(softplus(v)) for v in u]
    sg = [q(sigmoid(v)) for v in u]
    loss = q(sum(sp) * inv_b)
    # 2*h*coef : coef = -sg/B (pos) or +sg/B (neg); h is 0 where z <= 0.
    sign = [-1.0] * batch + [1.0] * batch
    coef = [q(sg[i] * (sign[i] * 2.0 * inv_b)) for i in range(2 * batch)]
    dz = [[q(h_all[i][j] * coef[i]) for j in range(len(h_all[0]))]
          for i in range(2 * batch)]
    dW = fx_matmul(transpose(x_all), dz)
    db = [q(sum(dz[i][j] for i in range(2 * batch))) for j in range(len(dz[0]))]
    lrq = q(lr)  # cfix(0.05) is stored with 16 fractional bits
    new_W = [[q(W[i][j] - q(lrq * dW[i][j])) for j in range(len(W[0]))] for i in range(len(W))]
    new_b = [q(b[j] - q(lrq * db[j])) for j in range(len(b))]
    return {"z": z_all, "h": h_all, "g": g_all, "u": u, "softplus": sp,
            "sigmoid": sg, "loss": loss, "dz": dz, "dW": dW, "db": db,
            "W": new_W, "b": new_b}


def fx_normalize(h, g):
    """Model of the MPC normalisation: h * (1/sqrt(g)), 0 when g == 0.

    PyTorch uses h / max(||h||, 1e-6).  In sfix(16,31) every non-zero h has
    ||h|| >= 2**-16 > 1e-6, so the eps clamp can only act on an all-zero row,
    whose output is 0 either way.  The MPC program therefore needs no eps."""
    out = []
    for row, gi in zip(h, g):
        if gi <= 0:
            out.append([0.0] * len(row))
        else:
            inv = q(1.0 / math.sqrt(gi))
            out.append([q(v * inv) for v in row])
    return out


def fixed_reference(fixture=FIXTURE):
    theta, lr = fixture["threshold"], fixture["learning_rate"]
    steps = fixture["updates_per_layer"]
    batch = fixture["batch_size"]
    params = [(qm(fixture["W1"]), qv(fixture["b1"])),
              (qm(fixture["W2"]), qv(fixture["b2"]))]
    x_all = qm(fixture["x_pos"]) + qm(fixture["x_neg"])
    result = {"layers": []}
    trained = []
    for W, b in params:
        updates = []
        for _ in range(steps):
            step = fx_layer_step(x_all[:batch], x_all[batch:], W, b, theta, lr)
            W, b = step["W"], step["b"]
            updates.append(step)
        trained.append((W, b))
        z = [[q(v + b[j]) for j, v in enumerate(row)] for row in fx_matmul(x_all, W)]
        h = relu(z)
        g = [q(sum(v * v for v in row)) for row in h]
        n = fx_normalize(h, g)
        result["layers"].append({"updates": updates, "final_h": h, "final_g": g,
                                 "norm": n})
        x_all = n
    result["final"] = trained
    return result


def flatten(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten(item)
    else:
        yield float(value)


def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(flatten(a), flatten(b)))


if __name__ == "__main__":
    ref = float_reference()
    fx = fixed_reference()
    print(json.dumps({"float": ref, "fixed": fx}, indent=1, default=list))
