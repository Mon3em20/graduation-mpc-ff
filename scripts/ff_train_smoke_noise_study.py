"""PLAINTEXT emulation of the fixed-point update resolution (NOT an MPC measurement).

Question: the MPC SGD step writes `W <- W - round(lr * dW)` on the 2^-16 grid, and the real runtime
rounds with the PROBABILISTIC (unbiased, stochastic) truncation.  Does that preserve learning when
late-training updates are only 1-3 ulp?  This script trains layer 2 (5 epochs from the post-layer-1
checkpoint) and layer 1 (5 epochs from init) with the baseline loop (`FF.train_layer_epoch`) using
three optimizers and compares validation accuracy (all-layer candidate inference, Benchmark v1):
  float   : baseline SGD (float32)
  grid_stochastic : weights on the 2^-16 grid, update stochastically rounded to the grid (unbiased)
  grid_nearest    : same grid, deterministic round-to-nearest (what a non-stochastic truncation would do)
Gradient/forward quantisation is NOT emulated here -- only the final update rounding, which the real
MPC runs show to dominate the update noise (see the verification of the MPC steps).

Usage: ~/venvs/mp-spdz-ml/bin/python scripts/ff_train_smoke_noise_study.py --output FILE.json
"""
import argparse
import importlib.util
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ff_baseline", ROOT / "src" / "baselines" / "ff.py")
FF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FF)
ULP = 2.0 ** -16


class GridSGD:
    """SGD on the sfix grid.  rounding: 'float' (plain SGD), 'stochastic' or 'nearest'."""

    def __init__(self, params, lr, rounding, generator):
        self.params, self.lr, self.rounding, self.gen = list(params), lr, rounding, generator
        if rounding != "float":
            with torch.no_grad():
                for p in self.params:
                    p.copy_(torch.round(p / ULP) * ULP)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            delta = self.lr * p.grad
            if self.rounding == "float":
                p.sub_(delta)
                continue
            x = delta / ULP
            if self.rounding == "stochastic":
                steps = torch.floor(x + torch.rand(x.shape, generator=self.gen))
            else:
                steps = torch.round(x)
            p.sub_(steps * ULP)


def accuracy(model, images, labels):
    with torch.no_grad():
        return 100.0 * (model.candidate_scores(images)[0].argmax(1) == labels).float().mean().item()


def train(seed, layer, rounding, epochs, start_state, train_ds, tr, va):
    random.seed(seed)
    torch.manual_seed(seed)
    model = FF.FF(128, 2)
    if start_state is not None:
        model.load_state_dict(start_state)
    loader = DataLoader(Subset(train_ds, tr), batch_size=FF.BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed + 77), num_workers=0)
    neg_rng = torch.Generator().manual_seed(seed + 1000)
    opt = GridSGD(model.layers[layer].parameters(), FF.LR, rounding, torch.Generator().manual_seed(seed + 5))
    losses = []
    for _ in range(epochs):
        m = FF.train_layer_epoch(model, layer, loader, opt, FF.THRESHOLD, neg_rng)
        losses.append(m["local_loss"])
    images = torch.stack([train_ds[i][0] for i in va])
    labels = torch.tensor([train_ds[i][1] for i in va])
    return model, losses, accuracy(model, images, labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=FF.EPOCHS_PER_LAYER)
    args = ap.parse_args()
    train_ds, _, tr, va, _ = FF.get_data()
    result = {"experiment_id": "SECURE-FF-TRAIN-SMOKE-v1", "kind": "plaintext_rounding_emulation",
              "note": "NOT an MPC measurement; only the final update rounding is emulated",
              "epochs": args.epochs, "runs": []}
    for seed in args.seeds:
        # layer-1 checkpoint reached with plain float SGD (common start for the layer-2 study)
        base, _, _ = train(seed, 0, "float", args.epochs, None, train_ds, tr, va)
        base_state = base.state_dict()
        for layer, start in ((0, None), (1, base_state)):
            for rounding in ("float", "stochastic", "nearest"):
                model, losses, acc = train(seed, layer, rounding, args.epochs, start, train_ds, tr, va)
                result["runs"].append({"seed": seed, "layer_trained": layer + 1, "rounding": rounding,
                                       "final_epoch_local_loss": losses[-1], "local_loss_by_epoch": losses,
                                       "val_accuracy_all_layers_pct": acc})
                print(seed, layer + 1, rounding, round(losses[-1], 4), round(acc, 1))
    args.output.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
