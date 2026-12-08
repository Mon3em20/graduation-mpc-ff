"""Plaintext references for the Secure-FF co-design variants (SECURE-FF-CODESIGN-v1).  NOT MPC evidence.

Variants (all share data split, ordering, initialisation, theta, loss, inference rule and checkpoint rule with M0):
  M0 : lr 0.01, secret L2 normalisation between the layers                    (ff_matched.mpc, historical)
  A  : lr 0.03, secret L2 normalisation                                       (ff_codesign_base.mpc)
  B  : lr 0.03, PUBLIC scale c = theta^-1/2 between the layers instead of the L2 normalisation (ff_codesign_fixednorm.mpc)

Two mathematically equivalent parametrisations of B are implemented and tested against each other:
  representation="original": layer-2 input x = c * h1, weights W2, plain SGD step eta on W2 and b2          (the lab definition)
  representation="folded"  : layer-2 input h1,        weights W2' = c W2, step eta*c^2 on W2' and eta on b2 (what the MPC program does)
For A and M0 both representations coincide.  The "stochastic" rounding mode emulates, in plaintext, the unbiased rounding of
the sfix(16,31) SGD step (and of the one-off product W2 * cfix(c)); it is an emulation of the update rounding only.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import ff_matched_reference as R  # noqa: E402  (read-only reuse of the validated M0 reference)

THETA = R.THETA
FIXED_SCALE = THETA ** -0.5
VARIANTS = {
    "M0": dict(lr=0.01, norm="l2", program="ff_matched.mpc"),
    "A": dict(lr=0.03, norm="l2", program="ff_codesign_base.mpc"),
    "B": dict(lr=0.03, norm="fixed", program="ff_codesign_fixednorm.mpc"),
}


def between_layers(h, norm, representation):
    """what layer 2 receives from layer 1's ReLU output h."""
    if norm == "l2":
        return R.l2_normalize(h)
    if norm == "fixed":
        return h * FIXED_SCALE if representation == "original" else h     # folded: scale lives in W2'
    raise ValueError(norm)


def candidate_scores(images, params, norm, representation):
    import numpy as np
    scores = np.zeros((len(images), 10))
    for c in range(10):
        x = R.add_label(images, np.full(len(images), c))
        total = 0.0
        for W, b in params:
            _, h = R.forward_layer(x, W, b)
            total = total + (h * h).sum(axis=1)
            x = between_layers(h, norm, representation)
        scores[:, c] = total
    return scores


def correct_count(images, labels, params, norm, representation):
    import numpy as np
    return int((np.argmax(candidate_scores(images, params, norm, representation), axis=1) == labels).sum())


def layer_lr(variant, layer, representation):
    """(weight step, bias step) of `layer` (0-based).  B/folded: weights of layer 2 use eta * c^2, biases eta."""
    v = VARIANTS[variant]
    eta = v["lr"]
    if variant == "B" and representation == "folded" and layer == 1:
        return eta * (1.0 / THETA), eta          # c^2 = 1/theta exactly (the program uses the constant 0.5)
    return eta, eta


def run_variant(variant, seed, data, profile="full", negatives="baseline", rounding="float", emulator_seed=0,
                representation="original"):
    """Benchmark-v1 FF procedure for `variant`; same return structure as ff_matched_reference.run_reference."""
    import numpy as np
    v = VARIANTS[variant]
    norm = v["norm"]
    cfg = R.profile_sizes(profile)
    n, epochs = cfg["train"], cfg["epochs"]
    orders = R.ff_epoch_orders(n, seed, R.LAYERS * epochs, cfg["batch"])
    params, _ = R.init_parameters(seed)
    rng = np.random.default_rng([emulator_seed, 1])
    neg_rng = np.random.default_rng([emulator_seed, 2])
    if rounding != "float":
        params = [(R.grid(W), R.grid(b)) for W, b in params]
    if variant == "B" and representation == "folded":                    # W2' = c * W2 (one rounded product per entry)
        W2, b2 = params[1]
        c_enc = round(FIXED_SCALE * 65536) / 65536.0                      # cfix(c)
        scaled = W2 * c_enc if rounding == "float" else R.sgd_step(np.zeros_like(W2), -W2 * c_enc, 1.0, rounding, rng)
        params[1] = (scaled, b2)
    baseline_offsets = (R.baseline_negative_offsets(seed, cfg["batch_sizes"], R.LAYERS * epochs)
                        if negatives == "baseline" else None)
    images, labels = data["train_x"], data["train_y"]
    history = []
    best_val, best_epoch, best_state = -1, 0, None
    for layer in range(R.LAYERS):
        lw, lb = layer_lr(variant, layer, representation)
        for epoch in range(epochs):
            order = orders[layer * epochs + epoch]
            loss_weighted = 0.0
            for batch_index, batch in enumerate(order):
                x_img, y = images[batch], labels[batch]
                if negatives == "baseline":
                    offsets = np.array(baseline_offsets[layer * epochs + epoch][batch_index])
                else:
                    offsets = neg_rng.integers(1, 10, size=len(batch))
                xp, xn = R.add_label(x_img, y), R.add_label(x_img, (y + offsets) % 10)
                for prior in range(layer):
                    W0, b0 = params[prior]
                    xp = between_layers(R.forward_layer(xp, W0, b0)[1], norm, representation)
                    xn = between_layers(R.forward_layer(xn, W0, b0)[1], norm, representation)
                W, b = params[layer]
                loss, gp, gn, dW, db = R.layer_gradients(xp, xn, W, b)
                params[layer] = (R.sgd_step(W, dW, lw, rounding, rng), R.sgd_step(b, db, lb, rounding, rng))
                loss_weighted += loss * len(batch)
            row = dict(layer=layer + 1, epoch=epoch + 1, local_loss=loss_weighted / n,
                       loss_weighted_sum=loss_weighted, val_correct=None)
            if layer == R.LAYERS - 1:
                row["val_correct"] = correct_count(data["val_x"], data["val_y"], params, norm, representation)
                if row["val_correct"] > best_val:                         # strictly better; first epoch always
                    best_val, best_epoch = row["val_correct"], epoch + 1
                    best_state = (params[layer][0].copy(), params[layer][1].copy())
            history.append(row)
    final = list(params)
    final[R.LAYERS - 1] = best_state
    return dict(history=history, best_epoch=best_epoch, best_val_correct=best_val,
                test_correct=correct_count(data["test_x"], data["test_y"], final, norm, representation),
                final_params=final, orders=orders)
