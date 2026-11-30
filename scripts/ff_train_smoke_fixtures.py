"""Plaintext fixtures for SECURE-FF-TRAIN-SMOKE-v1 (needs torch + ~/datasets/MNIST, no downloads).

Trains the Benchmark-v1 FF profile (seed 42, baseline `train_layer_epoch`) and exports three
checkpoints of the 784-128-128 model -- init, after layer 1 (5 epochs), after layer 2 (5 epochs)
-- plus ONE fixed training batch (the first batch of the seed-42 shuffled loader: 128 images and
labels) and public synthetic fixed negative offsets (uniform 1..9, torch seed 7).
Also writes scenarios.json: which checkpoint + which layer(s) each MPC training-step scenario uses.

Usage: ~/venvs/mp-spdz-ml/bin/python scripts/ff_train_smoke_fixtures.py --output-dir DIR
"""
import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ff_baseline", ROOT / "src" / "baselines" / "ff.py")
FF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FF)


def export(model, path):
    Path(path).write_text(json.dumps({
        "architecture": "784-128-128", "layout": "W[input][output]",
        "W1": model.layers[0].weight.detach().T.tolist(), "b1": model.layers[0].bias.detach().tolist(),
        "W2": model.layers[1].weight.detach().T.tolist(), "b2": model.layers[1].bias.detach().tolist()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    seed = args.seed
    train_ds, _, tr, _, _ = FF.get_data()
    random.seed(seed)
    torch.manual_seed(seed)
    model = FF.FF(128, 2)
    loader = DataLoader(Subset(train_ds, tr), batch_size=FF.BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    neg_rng = torch.Generator().manual_seed(seed + 1000)
    export(model, out / "model_init.json")
    for li, layer in enumerate(model.layers):
        optimizer = torch.optim.SGD(layer.parameters(), lr=FF.LR)
        for _ in range(FF.EPOCHS_PER_LAYER):
            FF.train_layer_epoch(model, li, loader, optimizer, FF.THRESHOLD, neg_rng)
        export(model, out / ("model_after_layer1.json" if li == 0 else "model_after_layer2.json"))
    images, labels = next(iter(DataLoader(Subset(train_ds, tr), batch_size=FF.BATCH_SIZE, shuffle=True,
                                          generator=torch.Generator().manual_seed(seed), num_workers=0)))
    gen = torch.Generator().manual_seed(7)
    offsets = torch.randint(1, 10, (len(labels),), generator=gen)
    (out / "batch.json").write_text(json.dumps({
        "source": "first batch of the seed-42 shuffled training loader (Benchmark-v1 profile)",
        "batch_size": len(labels), "images": images.reshape(len(labels), 784).tolist(),
        "labels": labels.tolist(), "fixed_offsets": offsets.tolist()}))
    scen = {
        "S1_init_L12": {"model": "model_init.json", "batch_size": 128,
                        "program_args": ["train", "diag", "L12", "128", "fixed"], "stage": "init, layers 1 then 2"},
        "S2_late_L1": {"model": "model_after_layer1.json", "batch_size": 128,
                       "program_args": ["train", "diag", "L1", "128", "fixed"], "stage": "layer 1 after 5 epochs"},
        "S3_early_L2": {"model": "model_after_layer1.json", "batch_size": 128,
                        "program_args": ["train", "diag", "L2", "128", "fixed"], "stage": "layer 2 at initialisation"},
        "S4_late_L2": {"model": "model_after_layer2.json", "batch_size": 128,
                       "program_args": ["train", "diag", "L2", "128", "fixed"], "stage": "layer 2 after 5 epochs"},
        "S5_init_L12_secure": {"model": "model_init.json", "batch_size": 128,
                               "program_args": ["train", "diag", "L12", "128", "secure"],
                               "stage": "init, secure random negatives (offsets opened in diag)"},
        "S6_init_L12_prod": {"model": "model_init.json", "batch_size": 128,
                             "program_args": ["train", "prod", "L12", "128", "secure"], "stage": "production-style openings"},
        "S8_init_L12_prod_fixed": {"model": "model_init.json", "batch_size": 128,
                                   "program_args": ["train", "prod", "L12", "128", "fixed"],
                                   "stage": "production-style openings, supplied offsets (exactly comparable)"},
        "S7_late_L2_prod": {"model": "model_after_layer2.json", "batch_size": 128,
                            "program_args": ["train", "prod", "L2", "128", "secure"], "stage": "production-style openings"},
    }
    (out / "scenarios.json").write_text(json.dumps(scen, indent=1))
    print("fixtures written to", out, file=sys.stderr)


if __name__ == "__main__":
    main()
