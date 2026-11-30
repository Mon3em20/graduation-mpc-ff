"""Isolated plaintext Forward-Forward co-design lab (does NOT modify src/baselines/ff.py).

Every option defaults to the project baseline (`src/baselines/ff.py`, Benchmark v1 FF profile).  One option is
changed per experiment.  The baseline module is imported only for its data split, label embedding and its
normalisation helper, so data indices / preprocessing are identical by construction.

Options
  loss      'threshold' : mean softplus(theta-g+) + mean softplus(g- -theta)            (project baseline)
            'symba'     : mean softplus(-alpha (g+ - g-))   (pairwise; Trifecta/SymBa; no threshold)
  goodness  'sumsq'     : sum_j relu(z_j)^2   (baseline)   | 'meansq' : mean_j relu(z_j)^2 (= sumsq / width)
  norm      'l2'        : h / max(||h||, 1e-6)  (baseline)  | 'fixed' : c * h, c public constant (default 1/sqrt(theta))
            'none'      : h
  neg       'uniform'   : (y + randint(1,9)) % 10   (baseline RNG stream)
            'public_offset' : identical distribution, drawn from an independent public stream (MPC candidate C)
  optimizer 'sgd' (baseline) | 'sgd_lr' sets lr | 'adam'
  epochs    epochs per layer

Per epoch (validation only, test never touched unless `final_test=True` and then only at the selected epoch):
  accuracy of three scoring policies on the SAME weights: layer1_only, layer2_only, all (g1+g2),
  goodness separation / saturation / dead-ReLU / norm diagnostics on the validation positive and negative rows.
Secret data are never involved: this is plaintext research code on public MNIST.
"""
from __future__ import annotations

import json
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.baselines import ff as base  # noqa: E402  (read-only reuse)

torch.set_num_threads(4)
_DATA_CACHE = {}


@dataclass
class Cfg:
    seed: int = 42
    layers: int = 2
    width: int = 128
    epochs: int = 5                 # epochs per layer
    lr: float = 0.01
    batch: int = 128
    optimizer: str = "sgd"
    momentum: float = 0.0
    theta: float = 2.0
    loss: str = "threshold"
    alpha: float = 1.0              # SymBa scale (on sum-of-squares goodness)
    goodness: str = "sumsq"
    norm: str = "l2"
    fixed_scale: float | None = None   # None -> 1/sqrt(theta)
    neg: str = "uniform"
    tag: str = ""
    final_test: bool = False
    extra: dict = field(default_factory=dict)


def get_split():
    if "split" not in _DATA_CACHE:
        train, test, tr, va, te = base.get_data()
        _DATA_CACHE["split"] = (train, test, tr, va, te)
        xv = torch.stack([train[i][0] for i in va]).reshape(len(va), -1)
        yv = torch.tensor([train[i][1] for i in va])
        xt = torch.stack([test[i][0] for i in te]).reshape(len(te), -1)
        yt = torch.tensor([test[i][1] for i in te])
        _DATA_CACHE["val"], _DATA_CACHE["test"] = (xv, yv), (xt, yt)
    return _DATA_CACHE["split"]


def goodness_fn(h, cfg):
    g = h.square().sum(1)
    return g / h.shape[1] if cfg.goodness == "meansq" else g


def threshold_eff(cfg):
    """theta is expressed on the SUM scale; meansq divides it by the width so both are comparable."""
    return cfg.theta / cfg.width if cfg.goodness == "meansq" else cfg.theta


def apply_norm(h, cfg):
    if cfg.norm == "l2":
        return base.normalized(h)
    if cfg.norm == "fixed":
        c = cfg.fixed_scale if cfg.fixed_scale is not None else cfg.theta ** -0.5
        return h * c
    if cfg.norm == "none":
        return h
    raise ValueError(cfg.norm)


def local_loss(gp, gn, cfg):
    if cfg.loss == "threshold":
        th = threshold_eff(cfg)
        return F.softplus(th - gp).mean() + F.softplus(gn - th).mean()
    if cfg.loss == "symba":
        a = cfg.alpha * (cfg.width if cfg.goodness == "meansq" else 1.0)
        return F.softplus(-a * (gp - gn)).mean()
    raise ValueError(cfg.loss)


def forward_layers(model, x, cfg, upto):
    """Return list of (post-ReLU activity) for layers 0..upto; inputs of later layers are normalised."""
    hs = []
    for li in range(upto + 1):
        h = F.relu(model.layers[li](x))
        hs.append(h)
        x = apply_norm(h, cfg)
    return hs


@torch.no_grad()
def candidate_goodness(model, images, cfg):
    """[n, 10, L] goodness of every layer for every candidate label."""
    out = []
    for label in range(10):
        y = torch.full((len(images),), label, dtype=torch.long)
        hs = forward_layers(model, base.add_label(images, y), cfg, len(model.layers) - 1)
        out.append(torch.stack([goodness_fn(h, cfg) for h in hs], dim=1))
    return torch.stack(out, dim=1)


def policy_predictions(G):
    L = G.shape[2]
    pred = {"layer1_only": G[:, :, 0].argmax(1), "all": G.sum(2).argmax(1)}
    if L > 1:
        pred["layer2_only"] = G[:, :, 1].argmax(1)
        pred["excluding_first"] = G[:, :, 1:].sum(2).argmax(1)
    return pred


@torch.no_grad()
def diagnostics(model, xv, yv, cfg, neg_labels):
    """Goodness / activity diagnostics on validation positives and (fixed-seed) negatives, per layer."""
    out = []
    pos = base.add_label(xv, yv)
    neg = base.add_label(xv, neg_labels)
    hp = forward_layers(model, pos, cfg, len(model.layers) - 1)
    hn = forward_layers(model, neg, cfg, len(model.layers) - 1)
    th = threshold_eff(cfg)
    for li in range(len(model.layers)):
        gp, gn = goodness_fn(hp[li], cfg), goodness_fn(hn[li], cfg)
        q = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])
        active = (hp[li] > 0).float()
        out.append(dict(
            layer=li + 1,
            pos_mean=gp.mean().item(), neg_mean=gn.mean().item(), gap=(gp - gn).mean().item(),
            pos_var=gp.var().item(), neg_var=gn.var().item(),
            pos_above_thr_pct=100 * (gp > th).float().mean().item(),
            neg_below_thr_pct=100 * (gn < th).float().mean().item(),
            pair_correct_pct=100 * (gp > gn).float().mean().item(),
            pos_q=torch.quantile(gp, q).tolist(), neg_q=torch.quantile(gn, q).tolist(),
            inactive_relu_pct=100 * (1 - active.mean().item()),
            dead_units_pct=100 * (active.sum(0) == 0).float().mean().item(),
            act_norm_mean=hp[li].norm(dim=1).mean().item(),
            act_norm_cv=(hp[li].norm(dim=1).std() / hp[li].norm(dim=1).mean()).item(),
            weight_norm=model.layers[li].weight.norm().item(),
        ))
    return out


def make_optimizer(params, cfg):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr)
    raise ValueError(cfg.optimizer)


def train_epoch(model, li, loader, opt, cfg, neg_rng, pub_rng):
    layer = model.layers[li]
    loss_sum = n = updates = 0
    gnorm_sum = 0.0
    t0 = time.perf_counter()
    for images, labels in loader:
        if cfg.neg == "uniform":
            negl = (labels + torch.randint(1, 10, labels.shape, generator=neg_rng)) % 10
        elif cfg.neg == "public_offset":
            negl = (labels + torch.randint(1, 10, labels.shape, generator=pub_rng)) % 10
        else:
            raise ValueError(cfg.neg)
        pos, neg = base.add_label(images, labels), base.add_label(images, negl)
        with torch.no_grad():
            for prior in model.layers[:li]:
                pos = apply_norm(F.relu(prior(pos)), cfg)
                neg = apply_norm(F.relu(prior(neg)), cfg)
        gp = goodness_fn(F.relu(layer(pos)), cfg)
        gn = goodness_fn(F.relu(layer(neg)), cfg)
        loss = local_loss(gp, gn, cfg)
        opt.zero_grad()
        loss.backward()
        gnorm_sum += torch.sqrt(sum((p.grad ** 2).sum() for p in layer.parameters())).item()
        opt.step()
        loss_sum += loss.item() * labels.numel()
        n += labels.numel()
        updates += 1
    return dict(local_loss=loss_sum / n, grad_norm=gnorm_sum / updates, updates=updates,
                presentations=2 * n, seconds=time.perf_counter() - t0)


def run(cfg: Cfg):
    train, test, tr, va, te = get_split()
    xv, yv = _DATA_CACHE["val"]
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = base.FF(cfg.width, cfg.layers)
    loader = DataLoader(Subset(train, tr), batch_size=cfg.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(cfg.seed), num_workers=0)
    neg_rng = torch.Generator().manual_seed(cfg.seed + 1000)
    pub_rng = torch.Generator().manual_seed(cfg.seed + 3000)
    diag_neg = (yv + torch.randint(1, 10, yv.shape, generator=torch.Generator().manual_seed(7))) % 10
    epochs, best = [], {}
    states = {}
    total_updates = total_pres = 0
    init_diag = {}
    for li in range(cfg.layers):
        opt = make_optimizer(model.layers[li].parameters(), cfg)
        init_diag[li + 1] = diagnostics(model, xv, yv, cfg, diag_neg)[li]   # layer li BEFORE its training
        for ep in range(1, cfg.epochs + 1):
            tm = train_epoch(model, li, loader, opt, cfg, neg_rng, pub_rng)
            total_updates += tm["updates"]
            total_pres += tm["presentations"]
            G = candidate_goodness(model, xv, cfg)
            preds = policy_predictions(G)
            acc = {k: 100 * (v == yv).float().mean().item() for k, v in preds.items()}
            conf = None
            if ep in (1, cfg.epochs) or True:
                conf = {k: torch.bincount(preds[k], minlength=10).tolist() for k in ("all", "layer1_only")}
            row = dict(layer=li + 1, epoch=ep, **tm, val_acc=acc, pred_hist=conf,
                       cumulative_updates=total_updates, cumulative_presentations=total_pres,
                       diag=diagnostics(model, xv, yv, cfg, diag_neg))
            epochs.append(row)
            if li == cfg.layers - 1:   # validation-only checkpoint selection for the last layer
                for pol in ("all",) + (("excluding_first",) if cfg.layers > 1 else ()):
                    if acc[pol] > best.get(pol, (-1,))[0]:
                        best[pol] = (acc[pol], ep)
                        states[pol] = {k: v.clone() for k, v in model.layers[li].state_dict().items()}
    result = dict(cfg=asdict(cfg), epochs=epochs, init_diag=init_diag,
                  best={k: dict(val_acc=v[0], epoch=v[1]) for k, v in best.items()},
                  train_seconds=sum(e["seconds"] for e in epochs),
                  total_updates=total_updates, total_presentations=total_pres)
    if cfg.final_test:
        xt, yt = _DATA_CACHE["test"]
        res = {}
        for pol, st in states.items():
            model.layers[-1].load_state_dict(st)
            G = candidate_goodness(model, xt, cfg)
            res[pol] = 100 * (policy_predictions(G)[pol] == yt).float().mean().item()
            if pol == "all":
                res["layer1_only"] = 100 * (policy_predictions(G)["layer1_only"] == yt).float().mean().item()
        result["test_at_val_selected"] = res
    return result


def save(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(result))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True, help="Cfg fields as JSON")
    a = ap.parse_args()
    r = run(Cfg(**json.loads(a.json)))
    save(r, a.out)
    print(a.out, r["best"])


# ---------------------------------------------------------------------------------------------
# Mono-Forward-style plaintext arm (separate local-learning alternative, NOT a drop-in FF change):
# each hidden layer owns a class-goodness projection M_i (width x 10, no bias) trained with local
# softmax cross-entropy on its own detached activity; single pass, no negative data, no label injection.
# Layers are updated jointly at every step on detached inputs (no gradient across layers).
# ---------------------------------------------------------------------------------------------
def run_mono(seed=42, epochs=5, lr=0.05, batch=128, width=128, layers=2, final_test=False):
    train, test, tr, va, te = get_split()
    xv, yv = _DATA_CACHE["val"]
    random.seed(seed); torch.manual_seed(seed)
    hid = nn.ModuleList([nn.Linear(784 if i == 0 else width, width) for i in range(layers)])
    heads = nn.ModuleList([nn.Linear(width, 10, bias=False) for _ in range(layers)])
    opt = torch.optim.SGD(list(hid.parameters()) + list(heads.parameters()), lr=lr)
    loader = DataLoader(Subset(train, tr), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)

    def logits_all(x):
        out = []
        for i in range(layers):
            h = F.relu(hid[i](x)); out.append(heads[i](h)); x = h.detach() if x.requires_grad is False else h
        return out

    def fwd(x, detach=True):
        out, h = [], x
        for i in range(layers):
            h = F.relu(hid[i](h.detach() if detach else h)); out.append(heads[i](h))
        return out

    rows = []
    for ep in range(1, epochs + 1):
        for images, labels in loader:
            x = images.reshape(len(images), -1)
            lo = fwd(x)
            loss = sum(F.cross_entropy(l, labels) for l in lo)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            lo = fwd(xv)
            rows.append(dict(epoch=ep, val_final=100 * (lo[-1].argmax(1) == yv).float().mean().item(),
                             val_cumulative=100 * (sum(lo).argmax(1) == yv).float().mean().item(),
                             val_layer1=100 * (lo[0].argmax(1) == yv).float().mean().item()))
    res = dict(seed=seed, epochs=rows, lr=lr, updates=epochs * len(loader),
               presentations=epochs * len(tr), params=sum(p.numel() for p in list(hid.parameters()) + list(heads.parameters())))
    if final_test:
        xt, yt = _DATA_CACHE["test"]
        with torch.no_grad():
            lo = fwd(xt)
            res["test_final"] = 100 * (lo[-1].argmax(1) == yt).float().mean().item()
            res["test_cumulative"] = 100 * (sum(lo).argmax(1) == yt).float().mean().item()
    return res
