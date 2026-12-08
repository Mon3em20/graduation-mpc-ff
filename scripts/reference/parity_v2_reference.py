"""Plaintext references and tolerance bands for PARITY-v2 (mpc/programs/v2/{ff_v2,bp_v2}.mpc).  NOT MPC evidence.

FF  : variants B (= SECURE-FF-CODESIGN-v1 B, folded parametrisation), C1 (identical function to B: exact
      reformulation), C2 (SymBa alpha=4, lr 0.01), C3 (depth 1: layer 1 only, per-epoch validation selection),
      and their combinations.  Built on the validated scripts/reference/ff_matched_reference.py helpers;
      for B it reproduces ff_codesign_reference.run_variant("B", representation="folded") exactly (tested).
BP  : Secure BP-v2 procedure computed DIRECTLY FROM THE BP-v2 INPUT BUNDLE (parameters and records are parsed from
      Input-P*-0 in the program's consumption order), float64, strict ReLU, stable softmax CE, SGD with the summed
      gradient and step lr/B, per-epoch validation with strict-improvement selection, test once.

rounding="stochastic" emulates the MPC update rounding (one unbiased rounding of every SGD step to 2^-16, which is
exactly what the fused PARITY-v2 step does); negatives="independent" draws offsets from a fresh stream (the MPC
sampler is fresh in every run).  Bands: mean +- max(5 sd, floor) over emulator replicates (rule of v1).
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import ff_matched_reference as R  # noqa: E402

THETA = R.THETA
FIXED_SCALE = THETA ** -0.5
ALPHA = 4.0


def ff_features(variant):
    f = variant.split("_")
    assert f[0] == "B" and set(f[1:]) <= {"C1", "C2", "C3"}
    return dict(symba="C2" in f, depth1="C3" in f, lr=0.01 if "C2" in f else 0.03)


# ------------------------------------------------------------------------------------------------------- FF
def symba_gradients(xp, xn, W, b, alpha=ALPHA):
    import numpy as np
    zp, hp = R.forward_layer(xp, W, b)
    zn, hn = R.forward_layer(xn, W, b)
    gp, gn = (hp * hp).sum(axis=1), (hn * hn).sum(axis=1)
    u = -alpha * (gp - gn)
    count = len(gp)
    loss = R.softplus(u).mean()
    s = R.sigmoid(u) / count
    dzp = 2.0 * hp * (-alpha * s)[:, None]
    dzn = 2.0 * hn * (alpha * s)[:, None]
    return float(loss), gp, gn, xp.T @ dzp + xn.T @ dzn, dzp.sum(axis=0) + dzn.sum(axis=0)


def ff_scores(images, params, depth1):
    import numpy as np
    scores = np.zeros((len(images), 10))
    use = params[:1] if depth1 else params
    for c in range(10):
        x = R.add_label(images, np.full(len(images), c))
        total = 0.0
        for W, b in use:
            _, h = R.forward_layer(x, W, b)
            total = total + (h * h).sum(axis=1)
            x = h                                   # folded public scale: layer 2 receives raw h1
        scores[:, c] = total
    return scores


def ff_correct(images, labels, params, depth1):
    import numpy as np
    return int((np.argmax(ff_scores(images, params, depth1), axis=1) == labels).sum())


def run_ff(variant, seed, data, profile="full", negatives="baseline", rounding="float", emulator_seed=0):
    import numpy as np
    feat = ff_features(variant)
    cfg = R.profile_sizes(profile)
    n, epochs = cfg["train"], cfg["epochs"]
    orders = R.ff_epoch_orders(n, seed, R.LAYERS * epochs, cfg["batch"])
    params, _ = R.init_parameters(seed)
    rng = np.random.default_rng([emulator_seed, 1])
    neg_rng = np.random.default_rng([emulator_seed, 2])
    if rounding != "float":
        params = [(R.grid(W), R.grid(b)) for W, b in params]
    W2, b2 = params[1]                                                   # W2' = c W2 (one rounded product)
    c_enc = round(FIXED_SCALE * 65536) / 65536.0
    params[1] = (W2 * c_enc if rounding == "float" else R.sgd_step(np.zeros_like(W2), -W2 * c_enc, 1.0, rounding, rng), b2)
    baseline_offsets = (R.baseline_negative_offsets(seed, cfg["batch_sizes"], R.LAYERS * epochs)
                        if negatives == "baseline" else None)
    images, labels = data["train_x"], data["train_y"]
    layers = 1 if feat["depth1"] else R.LAYERS
    sel = layers - 1
    history, best_val, best_epoch, best_state = [], -1, 0, None
    for layer in range(layers):
        lw = feat["lr"] * (1.0 / THETA if layer == 1 else 1.0)           # folded: eta c^2 on W2'
        lb = feat["lr"]
        for epoch in range(epochs):
            order = orders[layer * epochs + epoch]
            loss_weighted = 0.0
            for batch_index, batch in enumerate(order):
                x_img, y = images[batch], labels[batch]
                offsets = (np.array(baseline_offsets[layer * epochs + epoch][batch_index]) if negatives == "baseline"
                           else neg_rng.integers(1, 10, size=len(batch)))
                xp, xn = R.add_label(x_img, y), R.add_label(x_img, (y + offsets) % 10)
                for prior in range(layer):
                    W0, b0 = params[prior]
                    xp, xn = R.forward_layer(xp, W0, b0)[1], R.forward_layer(xn, W0, b0)[1]
                W, b = params[layer]
                grads = symba_gradients if feat["symba"] else R.layer_gradients
                loss, _, _, dW, db = grads(xp, xn, W, b)
                params[layer] = (R.sgd_step(W, dW, lw, rounding, rng), R.sgd_step(b, db, lb, rounding, rng))
                loss_weighted += loss * len(batch)
            row = dict(layer=layer + 1, epoch=epoch + 1, loss_weighted_sum=loss_weighted,
                       weighted_loss=loss_weighted / cfg["final_batch"], val_correct=None)
            if layer == sel:
                row["val_correct"] = ff_correct(data["val_x"], data["val_y"], params, feat["depth1"])
                if row["val_correct"] > best_val:
                    best_val, best_epoch = row["val_correct"], epoch + 1
                    best_state = (params[layer][0].copy(), params[layer][1].copy())
            history.append(row)
    final = list(params)
    final[sel] = best_state
    return dict(history=history, best_epoch=best_epoch, best_val_correct=best_val,
                test_correct=ff_correct(data["test_x"], data["test_y"], final, feat["depth1"]))


def ff_quantities(res):
    q = {f"train_L{r['layer']}E{r['epoch']}": r["weighted_loss"] for r in res["history"]}
    q.update({f"val_E{r['epoch']}": r["val_correct"] for r in res["history"] if r["val_correct"] is not None})
    q["best_val_correct"], q["test_correct"] = res["best_val_correct"], res["test_correct"]
    return q


# ------------------------------------------------------------------------------------------------------- BP
def read_bp_bundle(bundle):
    """Parse the BP-v2 bundle exactly in the program's consumption order."""
    import numpy as np
    meta = json.loads((Path(bundle) / "metadata.json").read_text())
    toks = [iter(Path(bundle, f"Input-P{p}-0").read_text().split()) for p in range(3)]

    def take(p, n):
        return np.array([float(next(toks[p])) for _ in range(n)])
    shapes = ([(784, 128), (128,), (128, 128), (128,), (128, 10), (10,)] if meta.get("hidden_layers", 2) == 2
              else [(784, 128), (128,), (128, 10), (10,)])          # depth control (_h1): W1 b1 W3 b3
    params = [take(0, int(np.prod(s))).reshape(s) for s in shapes]

    def records(n, owner_of):
        X, Y = np.zeros((n, 784)), np.zeros((n, 10))
        for i in range(n):
            o = owner_of(i)
            X[i], Y[i] = take(o, 784), take(o, 10)
        return X, Y
    val = records(meta["validation"], lambda i: i % 3)
    test = records(meta["test"], lambda i: i % 3)
    epochs = [records(meta["train"], lambda i: i % 3) for _ in range(meta["epochs"])]
    for p in range(3):
        assert next(toks[p], None) is None, f"P{p}: unread tokens left in the bundle"
    return meta, params, val, test, epochs


def bp_forward(X, P):
    """P = [W1, b1, (W2, b2,) W3, b3]; returns (hidden activations list, logits)."""
    import numpy as np
    hs, a = [], X
    for i in range(0, len(P) - 2, 2):
        z = a @ P[i] + P[i + 1]
        a = np.where(z > 0, z, 0.0)
        hs.append(a)
    return hs, a @ P[-2] + P[-1]


def bp_loss_probs(z, Y):
    import numpy as np
    m = z.max(axis=1, keepdims=True)
    e = np.exp(z - m)
    s = e.sum(axis=1, keepdims=True)
    return float(-(Y * (z - m - np.log(s))).sum()), e / s


def bp_eval(X, Y, P):
    import numpy as np
    _, z = bp_forward(X, P)
    loss, _ = bp_loss_probs(z, Y)
    return loss, int((np.argmax(z, axis=1) == np.argmax(Y, axis=1)).sum())


def run_bp(bundle, lr, rounding="float", emulator_seed=0, parsed=None):
    import numpy as np
    meta, params, (vx, vy), (tx, ty), epochs = parsed or read_bp_bundle(bundle)
    rng = np.random.default_rng([emulator_seed, 1])
    P = [R.grid(p) if rounding != "float" else p.copy() for p in params]
    sizes = meta["batch_sizes"]
    history, best_val, best_epoch, best_state = [], -1, 0, None
    for epoch, (X, Y) in enumerate(epochs):
        start, loss_sum = 0, 0.0
        for bsz in sizes:
            x, y = X[start:start + bsz], Y[start:start + bsz]
            start += bsz
            hs, z = bp_forward(x, P)
            loss, p = bp_loss_probs(z, y)
            loss_sum += loss
            acts, d, grads = [x] + hs, p - y, [None] * len(P)
            for layer in reversed(range(len(P) // 2)):       # same products as before for depth 2
                grads[2 * layer], grads[2 * layer + 1] = acts[layer].T @ d, d.sum(0)
                if layer:
                    d = (d @ P[2 * layer].T) * (acts[layer] > 0)
            P = [R.sgd_step(w, g, lr / bsz, rounding, rng) for w, g in zip(P, grads)]
        vloss, vcor = bp_eval(vx, vy, P)
        history.append(dict(epoch=epoch + 1, train_loss=loss_sum / meta["train"], val_loss=vloss / len(vx),
                            val_correct=vcor))
        if vcor > best_val:
            best_val, best_epoch, best_state = vcor, epoch + 1, [w.copy() for w in P]
    tloss, tcor = bp_eval(tx, ty, best_state)
    return dict(history=history, best_epoch=best_epoch, best_val_correct=best_val,
                test_loss=tloss / len(tx), test_correct=tcor)


def bp_quantities(res):
    q = {f"train_E{r['epoch']}": r["train_loss"] for r in res["history"]}
    q.update({f"val_E{r['epoch']}": r["val_correct"] for r in res["history"]})
    q["best_val_correct"], q["test_correct"] = res["best_val_correct"], res["test_correct"]
    return q


# ------------------------------------------------------------------------------------------------------- bands
def bands(replicates, count_floor, loss_rel_floor=0.02):
    out = {}
    for name in replicates[0]:
        vals = [r[name] for r in replicates]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        floor = count_floor if ("val" in name or "correct" in name) else loss_rel_floor * abs(mean)
        tol = max(5 * sd, floor)
        out[name] = dict(mean=mean, sd=sd, min=min(vals), max=max(vals), tolerance=tol, band=[mean - tol, mean + tol])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", choices=["ff", "bp"], required=True)
    ap.add_argument("--variant", default="B", help="FF variant (B, B_C1, ...) or BP lr tag (lr0.05)")
    ap.add_argument("--profile", choices=["full", "mini"], default="mini")
    ap.add_argument("--bundle", type=Path, help="BP-v2 bundle (bp only)")
    ap.add_argument("--replicates", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42, help="FF: utility = initialisation seed of the bundle; BP: label only (the bundle carries everything)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"refusing to overwrite {args.out}")
    if args.program == "ff":
        data = R.make_data(args.profile)
        ref = run_ff(args.variant, args.seed, data, args.profile)
        reps = [ff_quantities(run_ff(args.variant, args.seed, data, args.profile, "independent", "stochastic", s))
                for s in range(args.replicates)]
        refq, floor = ff_quantities(ref), 1
    else:
        lr = float(args.variant.split("_")[0][2:])     # lr0.05 or lr0.05_h1 (depth comes from the bundle)
        parsed = read_bp_bundle(args.bundle)
        assert parsed[0]["utility_seed"] == args.seed, f"bundle seed {parsed[0]['utility_seed']} != --seed {args.seed}"
        ref = run_bp(args.bundle, lr, parsed=parsed)
        reps = [bp_quantities(run_bp(args.bundle, lr, "stochastic", s, parsed)) for s in range(args.replicates)]
        refq, floor = bp_quantities(ref), 1
    out = dict(program=args.program, variant=args.variant, profile=args.profile, seed=args.seed, replicates=args.replicates,
               rule="mean +- max(5 sd, floor); floors: loss 2 % of mean, counts 1",
               kind="PLAINTEXT fixed-point-aware emulator (stochastic update rounding"
                    + (", fresh negatives" if args.program == "ff" else "") + "); not MPC",
               float_reference=refq, quantities=bands(reps, floor))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (v["band"] if isinstance(v, dict) else v) for k, v in out["quantities"].items()}, indent=0))


if __name__ == "__main__":
    main()
