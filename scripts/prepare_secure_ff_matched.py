"""Generate the immutable input bundle for SECURE-FF-MATCHED-v1 (does NOT run any MPC program).

Stream layout (per party, consumed in this order by mpc/programs/ff/ff_matched.mpc):
  P0 : W1[784x128] (row-major [input, output]), b1[128], W2[128x128], b2[128]  -- floats
  then, for every sample record owned by that party, in this global order:
     1. validation samples, position i        owner = i mod 3
     2. test samples,       position i        owner = i mod 3
     3. layer-1 epochs 1..E then layer-2 epochs 1..E (global layer-epoch 0 .. 2E-1), each walking the
        epoch's DataLoader order position g = 0..N-1          owner = g mod 3
  a record = 784 pixel floats followed by ONE integer label (0..9).  Negative labels and one-hot
  vectors do NOT appear anywhere: they are produced inside MPC.

The training order is ONE torch DataLoader (index dataset of length N, batch_size, shuffle=True,
generator=torch.Generator().manual_seed(seed), num_workers=0) iterated 2E times: the generator state
continues across layer-epochs and across the layer boundary, exactly like src/baselines/ff.py run().

Usage: python scripts/prepare_secure_ff_matched.py --seed 42 --output-dir DIR [--profile full|mini]
"""
import argparse
import csv
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_matched_reference as R  # noqa: E402

EXPERIMENT_ID = "SECURE-FF-MATCHED-v1"
PARTIES = 3
PROGRAM = ROOT / "mpc" / "programs" / "ff" / "ff_matched.mpc"
CONFIG = ROOT / "configs" / "ff_secure_matched.yaml"
PARAMETER_COUNT = 116992
RECORD_TOKENS = 784 + 1
ORDER_HASH_RULE = ("sha256 over UTF-8 text: each MNIST index as a decimal integer followed by a newline, "
                   "in training order for one layer-epoch")


def owner_of(position):
    return position % PARTIES


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def order_hash(indices):
    return hashlib.sha256("".join(f"{int(i)}\n" for i in indices).encode("utf-8")).hexdigest()


def serialized_parameters(seed):
    """W1[in,out], b1, W2[in,out], b2 as float lists in MPC input order (float64 of the float32 values)."""
    params, _ = R.init_parameters(seed)
    out = []
    for W, b in params:
        out.append([float(v) for v in W.flatten()])      # W is already [in, out] row-major
        out.append([float(v) for v in b])
    return out


def array_hash(arrays):
    import numpy as np
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.asarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def build_plan(profile, seed, tr, va, te):
    """List of (owner, phase, layer, epoch, position, mnist_index, batch) in exact consumption order,
    plus the epoch orders (positions and MNIST indices)."""
    cfg = R.profile_sizes(profile)
    orders = R.ff_epoch_orders(cfg["train"], seed, R.LAYERS * cfg["epochs"], cfg["batch"])
    pos_orders = [[p for batch in epoch for p in batch] for epoch in orders]
    mnist_orders = [[tr[p] for p in epoch] for epoch in pos_orders]
    plan = []
    for split, indices in (("validation", va), ("test", te)):
        for i, index in enumerate(indices):
            plan.append((owner_of(i), split, 0, 0, i, index, -1))
    for e, epoch in enumerate(mnist_orders):
        for g, index in enumerate(epoch):
            plan.append((owner_of(g), "train", e // cfg["epochs"] + 1, e % cfg["epochs"] + 1, g, index,
                         g // cfg["batch"]))
    return plan, pos_orders, mnist_orders


def expected_token_counts(plan):
    counts = [PARAMETER_COUNT, 0, 0]
    for record in plan:
        counts[record[0]] += RECORD_TOKENS
    return counts


def git_state():
    def run(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    return {"head": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current"),
            "dirty_paths": [line for line in run("status", "--porcelain").splitlines()
                            if any(p in line for p in ("scripts/", "src/", "mpc/", "configs/"))]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="utility seed: DataLoader + initialization")
    parser.add_argument("--initialization-seed", type=int, default=None,
                        help="defaults to --seed (the baseline uses one seed for both)")
    parser.add_argument("--profile", choices=sorted(R.PROFILES), default="full")
    args = parser.parse_args(argv)
    init_seed = args.seed if args.initialization_seed is None else args.initialization_seed
    output = args.output_dir.expanduser().resolve()
    if "Player-Data" in output.parts:
        raise SystemExit("Refusing to write inside Player-Data; choose a new experiment directory")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to use non-empty output directory: {output}")

    cfg = R.profile_sizes(args.profile)
    train_ds, test_ds, tr, va, te = R.load_split(args.profile)
    assert (len(tr), len(va), len(te)) == (cfg["train"], cfg["val"], cfg["test"])
    plan, pos_orders, mnist_orders = build_plan(args.profile, args.seed, tr, va, te)
    baseline = R.baseline_style_orders(tr, args.seed, R.LAYERS * cfg["epochs"], cfg["batch"])
    assert mnist_orders == baseline, "order differs from the Subset(...) baseline DataLoader"
    for epoch in mnist_orders:
        assert sorted(epoch) == sorted(tr) and len(set(epoch)) == len(tr)
    params = serialized_parameters(init_seed)
    assert sum(len(p) for p in params) == PARAMETER_COUNT

    output.mkdir(parents=True, exist_ok=True)
    streams = [(output / f"Input-P{p}-0").open("w") for p in range(PARTIES)]
    pixel_text = {}

    def record_text(ds_key, ds, index):
        key = (ds_key, index)
        if key not in pixel_text:
            image, label = ds[index]
            pixel_text[key] = (" ".join(str(float(v)) for v in image.flatten().tolist()), int(label))
        return pixel_text[key]

    try:
        for values in params:
            streams[0].write(" ".join(str(float(v)) for v in values) + "\n")
        for owner, phase, layer, epoch, position, index, batch in plan:
            text, label = record_text("test" if phase == "test" else "train",
                                      test_ds if phase == "test" else train_ds, index)
            streams[owner].write(f"{text}\n{label}\n")
    finally:
        for stream in streams:
            stream.close()

    with (output / "ownership_plan.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "layer", "epoch", "batch", "position", "mnist_index", "owner_party",
                    "tokens"])
        for owner, phase, layer, epoch, position, index, batch in plan:
            w.writerow([phase, layer, epoch, batch, position, index, owner, RECORD_TOKENS])
    (output / "data_order.json").write_text(json.dumps({
        "profile": args.profile, "seed": args.seed, "batch_size": cfg["batch"],
        "batch_sizes": cfg["batch_sizes"], "epochs_per_layer": cfg["epochs"],
        "train_mnist_indices": tr, "validation_mnist_indices": va, "test_mnist_indices": te,
        "layer_epoch_position_orders": pos_orders, "layer_epoch_mnist_orders": mnist_orders,
    }) + "\n")
    (output / "parameters.json").write_text(json.dumps({
        "architecture": "784-128-128", "seed": init_seed,
        "weight_layout": "[input, output] row-major (transposed from PyTorch [output, input])",
        "order": ["W1", "b1", "W2", "b2"], "parameters": params}) + "\n")

    token_counts = expected_token_counts(plan)
    owner_counts = {}
    for owner, phase, layer, epoch, *_ in plan:
        owner_counts.setdefault(f"{phase}" if phase != "train" else f"train_L{layer}E{epoch}",
                                [0] * PARTIES)[owner] += 1
    git = git_state()
    hashes = {f"Input-P{p}-0": sha256_file(output / f"Input-P{p}-0") for p in range(PARTIES)}
    layer_names = ["W1", "b1", "W2", "b2"]
    metadata = {
        "experiment_id": EXPERIMENT_ID, "profile": args.profile,
        "architecture": "784-128-128", "parameter_count": PARAMETER_COUNT,
        "dataset": "MNIST (torchvision, local copy ~/datasets, download=False)",
        "split_policy": "src.baselines.bp.datasets_and_indices (identical to src.baselines.ff.get_data; "
                        "asserted equal by scripts/build_ff_comparison_manifest.py)",
        "split_seed": 42, "utility_seed": args.seed, "initialization_seed": init_seed,
        "train_samples": cfg["train"], "validation_samples": cfg["val"], "test_samples": cfg["test"],
        "test_indices": "seeded official-test permutation positions 1000:2000 (profile mini: first 10)",
        "train_mnist_indices": tr, "validation_mnist_indices": va, "test_mnist_indices": te,
        "data_order": ("One DataLoader(index dataset, batch_size, shuffle=True, "
                       "generator=torch.Generator().manual_seed(seed), num_workers=0) iterated "
                       f"{R.LAYERS * cfg['epochs']} times (layer 1 epochs 1..{cfg['epochs']}, then layer 2 "
                       "epochs); the generator state is NOT restarted at the layer boundary. Positions are "
                       "mapped to MNIST indices through the training subset; verified equal to the "
                       "baseline loader DataLoader(Subset(...))."),
        "epoch_order_hash_rule": ORDER_HASH_RULE,
        "layer_epoch_order_mnist_index_sha256": [order_hash(o) for o in mnist_orders],
        "layer_epoch_order_position_sha256": [order_hash(o) for o in pos_orders],
        "batch_sizes_per_epoch": cfg["batch_sizes"], "batches_per_epoch": len(cfg["batch_sizes"]),
        "epochs_per_layer": cfg["epochs"], "updates_per_layer": cfg["updates_per_layer"],
        "total_updates": cfg["updates_per_layer"] * R.LAYERS,
        "ownership": "owner = position mod 3 (training: position within the layer-epoch's DataLoader order; "
                     "validation/test: sample position)",
        "owner_counts_per_phase": owner_counts,
        "record_format": "784 pixel floats (str(float(float32))) then one integer label; one-hot and "
                         "negatives are built inside MPC",
        "input_token_counts": {f"Input-P{p}-0": token_counts[p] for p in range(PARTIES)},
        "party0_parameters": {"order": layer_names, "layout": "[input, output] row-major",
                              "sha256_float64_le": array_hash(params),
                              "per_tensor_sha256": {n: array_hash([p]) for n, p in zip(layer_names, params)}},
        "hyperparameters": {"threshold": R.THETA, "learning_rate": R.LR, "batch_size": cfg["batch"],
                            "optimizer": "per-layer SGD", "normalization": "l2_normalize_rows_v1",
                            "negatives": "uniform incorrect label, generated inside MPC",
                            "inference": "ten-candidate all-layer goodness (Benchmark v1)",
                            "checkpoint": "layer-2 epoch with strictly best validation correct count"},
        "protocol": {"framework": "MP-SPDZ v0.4.4 (113c4e47dd94bca9ecab029d2f0abe649bea5c52)",
                     "protocol": "Rep3 Ring, 3 parties, semi-honest honest majority, 64-bit ring",
                     "fixed_point": "sfix(16,31), default probabilistic truncation, compile -M -E ring"},
        "sha256": hashes,
        "source_sha256": {
            "program": sha256_file(PROGRAM) if PROGRAM.exists() else None,
            "config": sha256_file(CONFIG) if CONFIG.exists() else None,
            "generator": sha256_file(Path(__file__)),
            "reference": sha256_file(ROOT / "scripts" / "reference" / "ff_matched_reference.py"),
        },
        "git": git,
        "created": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "profile": args.profile, "seed": args.seed,
                      "token_counts": metadata["input_token_counts"], "sha256": hashes}, indent=2))
    return metadata


if __name__ == "__main__":
    main()
