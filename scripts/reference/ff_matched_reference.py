"""Independent reference for SECURE-FF-MATCHED-v1 (Benchmark v1 Plain FF procedure).

Four outputs are kept distinct and must never be mixed:
  1. the recorded Plain FF baseline            (results/baselines/ff.csv, src/baselines/ff.py)
  2. THIS reference: a float64 re-implementation with MANUAL gradients (no autograd, no import of
     FF.train_layer_epoch) that follows the same procedure,
  3. a fixed-point-aware EMULATOR (`rounding="stochastic"`): the same procedure with weights on the
     sfix(16,31) grid and an unbiased stochastically-rounded SGD step.  It is a PLAINTEXT emulation of
     the update rounding only; it is not evidence about MPC behaviour,
  4. the actual Secure FF MPC run (never produced by this file).

Procedure (src/baselines/ff.py, Benchmark v1 profile):
  * model 784-128-128, ReLU (strict > 0), L2 normalisation between layers, theta = 2.0, goodness =
    sum of squared ReLU outputs BEFORE normalisation, local loss
    mean(softplus(theta - g+)) + mean(softplus(g- - theta)), per-layer SGD lr 0.01
  * ONE DataLoader(Subset(train, tr), batch_size, shuffle=True, generator=manual_seed(seed)) shared by
    ALL layer-epochs (generator state continues from layer 1 into layer 2)
  * negatives: (y + randint(1, 10)) mod 10, one draw of `batch` offsets per batch from a generator
    seeded seed + 1000 shared by all layer-epochs
  * layer-2 epochs are followed by validation with ten-candidate ALL-LAYER inference
    (argmax of g1 + g2, first index on ties); a checkpoint of layer 2 is kept when validation
    accuracy is STRICTLY better (the first epoch always is); the best checkpoint is restored for test.
The profile "mini" is the same procedure on a 20/10/10 sub-sample (rehearsal build only).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

THETA = 2.0
LR = 0.01
EPS = 1e-6           # F.normalize eps used by src/baselines/ff.py
ULP = 2.0 ** -16
WIDTH = 128
PIXELS = 784
LAYERS = 2

PROFILES = {
    # train/val/test sizes, batch size, epochs per layer, inference chunk (samples per MPC chunk)
    "full": dict(train=5000, val=1000, test=1000, batch=128, epochs=5, chunk=50),
    "mini": dict(train=20, val=10, test=10, batch=8, epochs=2, chunk=5),
}


def profile_sizes(profile):
    p = dict(PROFILES[profile])
    p["full_batches"] = p["train"] // p["batch"]
    p["final_batch"] = p["train"] - p["full_batches"] * p["batch"]
    p["batch_sizes"] = [p["batch"]] * p["full_batches"] + ([p["final_batch"]] if p["final_batch"] else [])
    p["updates_per_layer"] = len(p["batch_sizes"]) * p["epochs"]
    return p


def torch_modules():
    import torch
    return torch


# --------------------------------------------------------------------------------------------
# data selection and ordering
# --------------------------------------------------------------------------------------------
def load_split(profile="full"):
    """(train_ds, test_ds, tr, va, te) using the project's authoritative split (src.baselines.bp)."""
    from baselines.bp import datasets_and_indices
    train_ds, test_ds, tr, va, te = datasets_and_indices()
    n = PROFILES[profile]
    return train_ds, test_ds, tr[:n["train"]], va[:n["val"]], te[:n["test"]]


def image_label_arrays(ds, indices):
    """float32 images (as float64 numpy, exactly representable) and integer labels for `indices`."""
    import numpy as np
    images = np.empty((len(indices), PIXELS), dtype=np.float64)
    labels = np.empty(len(indices), dtype=np.int64)
    for row, index in enumerate(indices):
        image, label = ds[index]
        images[row] = image.flatten().double().numpy()
        labels[row] = int(label)
    return images, labels


class IndexDataset:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def ff_epoch_orders(n, seed, epochs, batch):
    """Per layer-epoch lists of batches (positions into the training subset) from ONE DataLoader
    instance (generator state continues across epochs, exactly as src/baselines/ff.py run())."""
    torch = torch_modules()
    from torch.utils.data import DataLoader
    loader = DataLoader(IndexDataset(n), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    return [[[int(v) for v in b] for b in loader] for _ in range(epochs)]


def baseline_style_orders(train_indices, seed, epochs, batch, dataset_length=60000):
    """MNIST-index epoch orders from DataLoader(Subset(<index dataset>, tr)) -- the baseline's exact
    loader construction, used to cross-check `ff_epoch_orders`."""
    torch = torch_modules()
    from torch.utils.data import DataLoader, Subset
    loader = DataLoader(Subset(IndexDataset(dataset_length), list(train_indices)), batch_size=batch,
                        shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    return [[int(v) for b in loader for v in b] for _ in range(epochs)]


def init_parameters(seed, width=WIDTH):
    """FF(width, 2) after torch.manual_seed(seed) (the baseline calls random.seed(seed);
    torch.manual_seed(seed); FF(...)).  Returns [(W[in,out], b)] as float64 numpy, plus PyTorch
    [out,in] tensors for hashing."""
    torch = torch_modules()
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    from baselines.ff import FF
    model = FF(width, LAYERS)
    params = []
    for layer in model.layers:
        params.append((layer.weight.detach().double().t().contiguous().numpy().copy(),
                       layer.bias.detach().double().numpy().copy()))
    return params, model


def baseline_negative_offsets(seed, batch_sizes, total_epochs):
    """The baseline's `torch.randint(1, 10, labels.shape, generator=neg_rng)` stream: one draw of
    len(batch) offsets per batch, in training order across ALL layer-epochs."""
    torch = torch_modules()
    gen = torch.Generator().manual_seed(seed + 1000)
    return [[torch.randint(1, 10, (size,), generator=gen).tolist() for size in batch_sizes]
            for _ in range(total_epochs)]


# --------------------------------------------------------------------------------------------
# numerics
# --------------------------------------------------------------------------------------------
def add_label(images, labels):
    x = images.copy()
    x[:, :10] = 0.0
    x[range(len(labels)), labels] = 1.0
    return x


def l2_normalize(h):
    import numpy as np
    norm = np.sqrt((h * h).sum(axis=1, keepdims=True))
    return h / np.maximum(norm, EPS)


def softplus(x):
    import numpy as np
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def sigmoid(x):
    import numpy as np
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def forward_layer(x, W, b):
    import numpy as np
    z = x @ W + b
    return z, np.where(z > 0, z, 0.0)


def layer_gradients(xp, xn, W, b, theta=THETA):
    """Manual local FF gradients for one layer on positive rows xp and negative rows xn (batch means).
    Returns (loss, g_pos, g_neg, dW, db)."""
    import numpy as np
    zp, hp = forward_layer(xp, W, b)
    zn, hn = forward_layer(xn, W, b)
    gp, gn = (hp * hp).sum(axis=1), (hn * hn).sum(axis=1)
    count = len(gp)
    loss = softplus(theta - gp).mean() + softplus(gn - theta).mean()
    dgp = -sigmoid(theta - gp) / count
    dgn = sigmoid(gn - theta) / count
    dzp = 2.0 * hp * dgp[:, None]            # h = 0 where z <= 0: strict ReLU derivative implied
    dzn = 2.0 * hn * dgn[:, None]
    dW = xp.T @ dzp + xn.T @ dzn
    db = dzp.sum(axis=0) + dzn.sum(axis=0)
    return float(loss), gp, gn, dW, db


def grid(x):
    import numpy as np
    return np.round(x / ULP) * ULP


def sgd_step(param, gradient, lr, rounding, rng):
    """param <- param - lr * gradient.  rounding: 'float' | 'stochastic' (unbiased rounding of the
    step to the sfix grid, as the probabilistic truncation of the MPC update does)."""
    import numpy as np
    step = lr * gradient
    if rounding == "float":
        return param - step
    x = step / ULP
    return param - np.floor(x + rng.random(x.shape)) * ULP


# --------------------------------------------------------------------------------------------
# inference (ten candidates, all layers)
# --------------------------------------------------------------------------------------------
def candidate_scores(images, params):
    """(N, 10) all-layer goodness S(c, x) = g1 + g2 with candidate label c embedded."""
    import numpy as np
    scores = np.zeros((len(images), 10))
    for c in range(10):
        x = add_label(images, np.full(len(images), c))
        total = 0.0
        for W, b in params:
            _, h = forward_layer(x, W, b)
            total = total + (h * h).sum(axis=1)
            x = l2_normalize(h)
        scores[:, c] = total
    return scores


def predict(images, params):
    import numpy as np
    return np.argmax(candidate_scores(images, params), axis=1)      # first maximal index on ties


def correct_count(images, labels, params):
    return int((predict(images, params) == labels).sum())


# --------------------------------------------------------------------------------------------
# full procedure
# --------------------------------------------------------------------------------------------
def run_reference(seed, data, profile="full", negatives="baseline", rounding="float",
                  emulator_seed=0, lr=LR):
    """Run the Benchmark-v1 Plain FF procedure and return its history.

    data      : dict from `make_data(...)`
    negatives : 'baseline' -> the plaintext baseline's own offset stream (torch generator seed+1000);
                'independent' -> numpy stream seeded `emulator_seed` (distributionally equal, as the MPC
                sampler is: same uniform {1..9} law, different stream)
    rounding  : 'float' (reference) | 'stochastic' (fixed-point-aware emulator of the update rounding)
    """
    import numpy as np
    cfg = profile_sizes(profile)
    n, epochs = cfg["train"], cfg["epochs"]
    orders = ff_epoch_orders(n, seed, LAYERS * epochs, cfg["batch"])
    params, _ = init_parameters(seed)
    rng = np.random.default_rng([emulator_seed, 1])
    neg_rng = np.random.default_rng([emulator_seed, 2])
    if rounding != "float":
        params = [(grid(W), grid(b)) for W, b in params]
    baseline_offsets = (baseline_negative_offsets(seed, cfg["batch_sizes"], LAYERS * epochs)
                        if negatives == "baseline" else None)
    images, labels = data["train_x"], data["train_y"]
    history, best = [], None
    best_val, best_epoch, best_state = -1, 0, None
    for layer in range(LAYERS):
        for epoch in range(epochs):
            order = orders[layer * epochs + epoch]
            loss_weighted = 0.0
            pos_above = neg_below = 0
            for batch_index, batch in enumerate(order):
                x_img = images[batch]
                y = labels[batch]
                if negatives == "baseline":
                    offsets = np.array(baseline_offsets[layer * epochs + epoch][batch_index])
                else:
                    offsets = neg_rng.integers(1, 10, size=len(batch))
                xp = add_label(x_img, y)
                xn = add_label(x_img, (y + offsets) % 10)
                for prior in range(layer):                      # frozen earlier layers
                    W0, b0 = params[prior]
                    xp = l2_normalize(forward_layer(xp, W0, b0)[1])
                    xn = l2_normalize(forward_layer(xn, W0, b0)[1])
                W, b = params[layer]
                loss, gp, gn, dW, db = layer_gradients(xp, xn, W, b)
                params[layer] = (sgd_step(W, dW, lr, rounding, rng), sgd_step(b, db, lr, rounding, rng))
                loss_weighted += loss * len(batch)
                pos_above += int((gp > THETA).sum())
                neg_below += int((gn < THETA).sum())
            row = dict(layer=layer + 1, epoch=epoch + 1, local_loss=loss_weighted / n,
                       loss_weighted_sum=loss_weighted, val_correct=None)
            if layer == LAYERS - 1:
                row["val_correct"] = correct_count(data["val_x"], data["val_y"], params)
                if row["val_correct"] > best_val:               # strictly better (first epoch always)
                    best_val, best_epoch = row["val_correct"], epoch + 1
                    best_state = (params[layer][0].copy(), params[layer][1].copy())
            history.append(row)
    final = list(params)
    final[LAYERS - 1] = best_state
    return dict(history=history, best_epoch=best_epoch, best_val_correct=best_val,
                test_correct=correct_count(data["test_x"], data["test_y"], final),
                final_params=final, orders=orders)


def make_data(profile="full"):
    train_ds, test_ds, tr, va, te = load_split(profile)
    train_x, train_y = image_label_arrays(train_ds, tr)
    val_x, val_y = image_label_arrays(train_ds, va)
    test_x, test_y = image_label_arrays(test_ds, te)
    return dict(train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y,
                test_x=test_x, test_y=test_y, tr=tr, va=va, te=te)


def update_constants(lr, batch):
    """(A, S): lr / batch = A * 2^-S with A in [0.5, 1) -- the pair the MPC program encodes
    (cfix A, cfix 2^-S), see ff_train_smoke.mpc.  Returns also the encoded values and relative error."""
    import math
    shift = int(math.floor(math.log(1.0 / (lr / batch), 2)))
    a = (lr / batch) * 2 ** shift
    a_enc = round(a * 65536) / 65536.0
    return dict(batch=batch, shift=shift, a=a, a_encoded=a_enc, a_relative_error=(a_enc - a) / a,
                scale_exact=2.0 ** -shift, effective=a_enc * 2.0 ** -shift,
                relative_error_vs_lr_over_batch=(a_enc * 2.0 ** -shift - lr / batch) / (lr / batch))
