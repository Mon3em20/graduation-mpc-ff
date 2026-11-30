"""Width-128 activation / goodness / range audit of the PLAINTEXT FF baseline.

Trains the Benchmark-v1 FF profile (784-128-128, theta 2.0, lr 0.01, batch 128,
5 epochs per layer, 5,000 training samples, uniform incorrect-label
negatives) with the baseline's own `train_layer_epoch`, for several seeds, and
records fixed-point-relevant statistics at initialisation, after layer 1 and
after layer 2.  Nothing here is MPC: these are plaintext float32 measurements
used to judge whether sfix(16,31) ranges are safe.

Models are the FINAL-epoch models (no validation checkpoint selection), i.e.
all-layers inference as in Benchmark v1.  The seed-42 model is also exported as
the deterministic fixture for the MPC inference / forward smoke tests.

Usage (needs torch+torchvision and ~/datasets/MNIST; no downloads):
    ~/venvs/mp-spdz-ml/bin/python scripts/ff_prescale_audit.py --output-dir DIR
"""
import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ff_baseline", ROOT / "src" / "baselines" / "ff.py")
FF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FF)

ULP = 2.0 ** -16
SFIX_MAX = 2.0 ** 15           # sfix(16,31): |x| < 2^(k-f-1)


def describe(x):
    x = x.double().flatten()
    q = torch.quantile(x, torch.tensor([0.001, 0.5, 0.999], dtype=torch.float64))
    return {"min": x.min().item(), "p0.1": q[0].item(), "median": q[1].item(),
            "p99.9": q[2].item(), "max": x.max().item(),
            "mean": x.mean().item(), "var": x.var().item()}


def layer_stats(model, images, labels, generator, layers_trained):
    """Statistics for positive and negative inputs through all layers."""
    neg_labels = FF.sample_negative_labels(labels, generator)
    out = {"layers": []}
    with torch.no_grad():
        branches = {"pos": FF.add_label(images, labels), "neg": FF.add_label(images, neg_labels)}
        state = dict(branches)
        goodness = {"pos": [], "neg": []}
        for li, layer in enumerate(model.layers):
            record = {"layer": li + 1}
            for name in ("pos", "neg"):
                z = layer(state[name])
                h = F.relu(z)
                g = h.square().sum(1)
                goodness[name].append(g)
                nz = h[h > 0]
                small_rows = ((h > 0).any(1) & (torch.round(g / ULP) == 0)).sum().item()
                record[name] = {
                    "pre_relu": describe(z), "post_relu": describe(h),
                    "frac_zero": (h == 0).float().mean().item(),
                    "min_nonzero_activation": nz.min().item() if nz.numel() else None,
                    "n_nonzero_below_2^-8": int((nz < 2 ** -8).sum()),
                    "n_nonzero_below_2^-9": int((nz < 2 ** -9).sum()),
                    "n_nonzero_below_2^-16": int((nz < 2 ** -16).sum()),
                    "goodness": describe(g),
                    "min_nonzero_goodness": g[g > 0].min().item() if (g > 0).any() else None,
                    "rows_all_zero": int((g == 0).sum()),
                    "rows_nonzero_but_g_rounds_to_zero_ulp": small_rows,
                    "norm_min_nonzero": g[g > 0].sqrt().min().item() if (g > 0).any() else None,
                    "norm_max": g.sqrt().max().item(),
                    "softplus_input_range": None,
                }
                state[name] = FF.normalized(h)
            out["layers"].append(record)
    theta = FF.THRESHOLD
    for li in range(len(model.layers)):
        u_pos = theta - goodness["pos"][li]
        u_neg = goodness["neg"][li] - theta
        out["layers"][li]["softplus_input_range"] = {
            "u_pos_min": u_pos.min().item(), "u_pos_max": u_pos.max().item(),
            "u_neg_min": u_neg.min().item(), "u_neg_max": u_neg.max().item()}
    return out


def grad_stats(model, layer_index, batch, generator):
    images, labels = batch
    neg = FF.sample_negative_labels(labels, generator)
    pos_x, neg_x = FF.add_label(images, labels), FF.add_label(images, neg)
    with torch.no_grad():
        for prior in model.layers[:layer_index]:
            pos_x = FF.normalized(F.relu(prior(pos_x)))
            neg_x = FF.normalized(F.relu(prior(neg_x)))
    layer = model.layers[layer_index]
    layer.zero_grad()
    gp = F.relu(layer(pos_x)).square().sum(1)
    gn = F.relu(layer(neg_x)).square().sum(1)
    loss = F.softplus(FF.THRESHOLD - gp).mean() + F.softplus(gn - FF.THRESHOLD).mean()
    loss.backward()
    return {"layer": layer_index + 1, "loss": loss.item(),
            "max_abs_dW": layer.weight.grad.abs().max().item(),
            "max_abs_db": layer.bias.grad.abs().max().item(),
            "max_abs_W": layer.weight.abs().max().item(),
            "max_abs_b": layer.bias.abs().max().item()}


def predict_all_layers(model, images):
    """Baseline all-layer candidate scores: FF.candidate_scores (src/baselines/ff.py)."""
    with torch.no_grad():
        return model.candidate_scores(images)[0]


def run_seed(seed, train_ds, tr, va, epochs):
    random.seed(seed)
    torch.manual_seed(seed)
    model = FF.FF(128, 2)
    loader = DataLoader(Subset(train_ds, tr), batch_size=FF.BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_images = torch.stack([train_ds[i][0] for i in va])
    val_labels = torch.tensor([train_ds[i][1] for i in va])
    neg_rng = torch.Generator().manual_seed(seed + 1000)
    stat_rng = lambda: torch.Generator().manual_seed(seed + 5000)  # noqa: E731
    result = {"seed": seed, "stages": {}, "gradients": []}
    result["stages"]["init"] = layer_stats(model, val_images, val_labels, stat_rng(), 0)
    first_batch = next(iter(loader))
    result["gradients"].append({"stage": "init", **grad_stats(model, 0, first_batch, stat_rng())})
    for li, layer in enumerate(model.layers):
        optimizer = torch.optim.SGD(layer.parameters(), lr=FF.LR)
        for epoch in range(1, epochs + 1):
            FF.train_layer_epoch(model, li, loader, optimizer, FF.THRESHOLD, neg_rng)
            if epoch in (1, epochs):
                result["gradients"].append({"stage": f"layer{li + 1}_epoch{epoch}",
                                            **grad_stats(model, li, first_batch, stat_rng())})
        result["stages"][f"after_layer{li + 1}"] = layer_stats(
            model, val_images, val_labels, stat_rng(), li + 1)
    scores = predict_all_layers(model, val_images)
    result["val_accuracy_all_layers_pct"] = 100.0 * (scores.argmax(1) == val_labels).float().mean().item()
    result["score_range"] = {"min": scores.min().item(), "max": scores.max().item()}
    # exact ties in the 10-candidate score (float32) would make argmax order matter
    top2 = scores.topk(2, dim=1).values
    gap = top2[:, 0] - top2[:, 1]
    result["min_top2_gap"] = gap.min().item()
    result["top2_gap_fraction_below"] = {str(t): (gap < t).float().mean().item()
                                         for t in (3e-5, 1e-4, 3e-4, 1e-3, 1e-2)}
    return model, result


def export_model(model, path):
    """[input, output] row-major weights + biases for the MPC fixtures."""
    payload = {"architecture": "784-128-128", "layout": "W[input][output]",
               "W1": model.layers[0].weight.detach().T.tolist(),
               "b1": model.layers[0].bias.detach().tolist(),
               "W2": model.layers[1].weight.detach().T.tolist(),
               "b2": model.layers[1].bias.detach().tolist()}
    Path(path).write_text(json.dumps(payload))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=FF.EPOCHS_PER_LAYER)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    train_ds, test_ds, tr, va, te = FF.get_data()
    summary = {"experiment_id": "SECURE-FF-PRESCALE-v1", "kind": "plaintext_float32_audit",
               "profile": {"architecture": "784-128-128", "threshold": FF.THRESHOLD,
                           "lr": FF.LR, "batch_size": FF.BATCH_SIZE,
                           "epochs_per_layer": args.epochs, "train": len(tr), "validation": len(va),
                           "negatives": "uniform_random incorrect label"},
               "sfix_limits": {"ulp": ULP, "max_abs": SFIX_MAX},
               "torch": torch.__version__, "seeds": []}
    for seed in args.seeds:
        model, result = run_seed(seed, train_ds, tr, va, args.epochs)
        summary["seeds"].append(result)
        if seed == args.seeds[0]:
            export_model(model, args.output_dir / f"ff_model_seed{seed}.json")
            test_images = torch.stack([test_ds[i][0] for i in te[:16]])
            test_labels = [test_ds[i][1] for i in te[:16]]
            baseline_scores = predict_all_layers(model, test_images)
            (args.output_dir / f"mnist_test_subset_seed{seed}.json").write_text(json.dumps({
                "indices": te[:16], "labels": test_labels,
                "images": test_images.reshape(16, 784).tolist(),
                "baseline_float32_scores": baseline_scores.tolist(),
                "baseline_float32_predictions": baseline_scores.argmax(1).tolist()}))
        print(seed, "val acc", result["val_accuracy_all_layers_pct"], file=sys.stderr)
    (args.output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
