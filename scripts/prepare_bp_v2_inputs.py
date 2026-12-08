"""Input bundle for PARITY-v2 Secure BP (mpc/programs/v2/bp_v2.mpc).

Same records as SECURE-BP-MATCHED-v1 (scripts/prepare_secure_bp_matched.py is imported read-only, so the
initial parameters, the per-epoch DataLoader orders, the record format (784 pixel floats + 10 one-hot floats)
and the ownership rule are identical by construction).  ONE difference: the stream order.

    v1 : parameters (P0) | training epochs 1..E | validation | test
    v2 : parameters (P0) | validation | test | training epochs 1..E

v2 needs the validation set inside the circuit before training starts, because Secure BP-v2 evaluates the
validation set after every epoch and selects the checkpoint secretly (the policy Secure FF already uses).

Profiles: full = 5,000/1,000/1,000, batch 128 (+8), 5 epochs (the benchmark); mini = 20/10/10, batch 8 (+4),
2 epochs (code-path rehearsal; the first 20/10/10 indices of the same split, like the FF mini bundle).

--hidden-layers 1 (DEPTH CONTROL, 2026-12-08): parameters of the one-hidden-layer BP 784-128-10 (W1 b1 W3 b3),
initialised exactly like the plaintext control experiments/fairness/bp_depth_control.py (torch.manual_seed(seed),
then the model); the records are unchanged.  Default 2 = the benchmark network, bundle unchanged.

--compare-v1 <dir> checks, token by token, that the full v2 streams are a reordering of the v1 bundle's streams.
Never writes into an existing non-empty directory or into Player-Data.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import prepare_secure_bp_matched as v1  # noqa: E402  (read-only reuse)
from secure_bp_input import input_hashes, write_values  # noqa: E402

EXPERIMENT_ID = "PARITY-v2-BP"


def serialized_parameters_1hidden(seed):
    """784-128-10 parameters in MPC input order W1[in,out], b1, W3[in,out], b3 (same init rule as v1)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    l1, l2 = model[1], model[3]
    return (v1.transpose_linear(l1.weight.detach().flatten().tolist(), 128, 784), l1.bias.detach().tolist(),
            v1.transpose_linear(l2.weight.detach().flatten().tolist(), 10, 128), l2.bias.detach().tolist())
PROFILES = {"full": dict(train=5000, val=1000, test=1000, batch=128, epochs=5),
            "mini": dict(train=20, val=10, test=10, batch=8, epochs=2)}


def orders(train_indices, seed, profile):
    p = PROFILES[profile]
    tr = train_indices[:p["train"]]
    if profile == "full":
        positions, mnist = v1.training_orders(tr, seed)
        v1.assert_matches_baseline(tr, positions, mnist, seed)
        return mnist
    batches = v1.dataloader_epoch_orders(v1.IndexDataset(len(tr)), seed, p["epochs"], p["batch"])
    return [[tr[pos] for batch in epoch for pos in batch] for epoch in batches]


def plan_v2(mnist_orders, val, test):
    """(owner, split, mnist_index) in v2 consumption order."""
    for split, indices in (("validation", val), ("test", test)):
        for sample, index in enumerate(indices):
            yield v1.owner_of(sample), split, index
    for order in mnist_orders:
        for position, index in enumerate(order):
            yield v1.owner_of(position), "train", index


def batch_sizes(n, b):
    full, rest = divmod(n, b)
    return [b] * full + ([rest] if rest else [])


def tokens(path):
    with open(path) as f:
        for line in f:
            yield from line.split()


def compare_with_v1(v1_dir, v2_dir, params_count):
    """Each party's v2 stream must equal its v1 stream with the (val, test) block moved in front of training."""
    for party in range(3):
        a = list(tokens(Path(v1_dir) / f"Input-P{party}-0"))
        b = list(tokens(Path(v2_dir) / f"Input-P{party}-0"))
        assert len(a) == len(b), f"P{party}: token counts differ {len(a)} vs {len(b)}"
        head = params_count if party == 0 else 0
        n_eval = sum(1 for s in range(1000) if s % 3 == party) * 2 * 794   # validation + test records of this party
        assert a[:head] == b[:head], f"P{party}: parameters differ"
        train_v1, eval_v1 = a[head:len(a) - n_eval], a[len(a) - n_eval:]
        eval_v2, train_v2 = b[head:head + n_eval], b[head + n_eval:]
        assert eval_v1 == eval_v2, f"P{party}: validation/test block differs"
        assert train_v1 == train_v2, f"P{party}: training block differs"
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--initialization-seed", type=int, default=42)
    ap.add_argument("--hidden-layers", type=int, choices=(1, 2), default=2)
    ap.add_argument("--compare-v1", type=Path, help="v1 bundle dir (full profile only)")
    args = ap.parse_args()
    out = args.output_dir.expanduser().resolve()
    if "Player-Data" in out.parts:
        sys.exit("refusing to write inside Player-Data")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to use non-empty output directory: {out}")
    p = PROFILES[args.profile]

    train_ds, test_ds, tr, va, te = v1.datasets_and_indices()
    mnist_orders = orders(tr, args.seed, args.profile)
    val, test = va[:p["val"]], te[:p["test"]]
    if args.hidden_layers == 2:
        params = v1.serialized_parameters(args.initialization_seed)
        arch, n_params = v1.ARCHITECTURE, v1.PARAMETER_COUNT
    else:
        assert not args.compare_v1, "--compare-v1 only applies to the 2-hidden-layer bundle"
        params = serialized_parameters_1hidden(args.initialization_seed)
        arch, n_params = "784-128-10", sum(len(x) for x in params)
        assert n_params == 101770, n_params
    plan = list(plan_v2(mnist_orders, val, test))

    out.mkdir(parents=True, exist_ok=True)
    streams = [(out / f"Input-P{q}-0").open("w") for q in range(3)]
    try:
        v1.write_inputs(streams, params, plan, train_ds, test_ds)
    finally:
        for s in streams:
            s.close()

    labels = {"validation": [train_ds.targets[i].item() for i in val],
              "test": [test_ds.targets[i].item() for i in test]}
    meta = {
        "experiment_id": EXPERIMENT_ID, "profile": args.profile, "architecture": arch,
        "parameter_count": n_params, "split_seed": 42, "utility_seed": args.seed,
        "initialization_seed": args.initialization_seed,
        "train": p["train"], "validation": p["val"], "test": p["test"], "batch": p["batch"], "epochs": p["epochs"],
        "batch_sizes": batch_sizes(p["train"], p["batch"]),
        "stream_order": ("P0 parameters W1[in,out] b1 W2 b2 W3 b3" if args.hidden_layers == 2 else
                         "P0 parameters W1[in,out] b1 W3[in,out] b3") + " | validation | test | training epochs; "
                        "record = 784 pixel floats + 10 one-hot floats; owner = position mod 3",
        "hidden_layers": args.hidden_layers,
        "records_from": "scripts/prepare_secure_bp_matched.py (imported): parameters, DataLoader orders, record writer",
        "epoch_order_mnist_index_sha256": [v1.order_hash(o) for o in mnist_orders],
        "labels": labels,
        "sha256": input_hashes(out),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "v1_generator_sha256": hashlib.sha256(Path(v1.__file__).read_bytes()).hexdigest(),
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
    }
    if args.compare_v1:
        assert args.profile == "full"
        meta["v1_reordering_check"] = {"v1_bundle": str(args.compare_v1.resolve()),
                                       "passed": compare_with_v1(args.compare_v1, out, v1.PARAMETER_COUNT)}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("profile", "sha256")} | {"check": meta.get("v1_reordering_check")}, indent=2))


if __name__ == "__main__":
    main()
