"""Read-only verification of a generated SECURE-FF-MATCHED-v1 input bundle.

Independent of the generator's data-plan code: Input-P{0,1,2}-0 are parsed token by token and compared with
  * a freshly seeded PyTorch FF(128, 2) (initial parameters, transposed to [input, output]),
  * the REAL baseline loader construction  DataLoader(Subset(train_ds, tr), batch_size, shuffle=True,
    generator=torch.Generator().manual_seed(seed), num_workers=0)  iterated 2E times (images and labels come
    out of the dataset, not from index bookkeeping),
  * the project split (src.baselines.ff.get_data == src.baselines.bp.datasets_and_indices),
  * the MPC consumption order documented in mpc/programs/ff/ff_matched.mpc.
Writes verification_summary.json into the bundle only when --write-summary is given.

Usage: ~/venvs/mp-spdz-ml/bin/python scripts/verify/verify_secure_ff_matched_inputs.py BUNDLE [--write-summary]
"""
import argparse
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "reference"))

PARTIES = 3
PARAMETER_COUNT = 116992
RECORD_TOKENS = 785


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def order_hash(indices):
    return hashlib.sha256("".join(f"{int(i)}\n" for i in indices).encode("utf-8")).hexdigest()


class TokenStream:
    """Sequential token reader over a whitespace separated text file (constant memory)."""

    def __init__(self, path):
        self._file = open(path, "r")
        self._tokens = (tok for line in self._file for tok in line.split())
        self.count = 0

    def take(self, n):
        out = list(itertools.islice(self._tokens, n))
        self.count += len(out)
        if len(out) != n:
            raise EOFError("input stream ended early")
        return out

    def rest(self):
        remaining = sum(1 for _ in self._tokens)
        self.count += remaining
        return remaining

    def close(self):
        self._file.close()


def expected_counts(records_per_party):
    return [PARAMETER_COUNT + RECORD_TOKENS * records_per_party[0],
            RECORD_TOKENS * records_per_party[1], RECORD_TOKENS * records_per_party[2]]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--write-summary", action="store_true")
    args = parser.parse_args(argv)
    bundle = args.bundle
    meta = json.loads((bundle / "metadata.json").read_text())
    profile, seed, init_seed = meta["profile"], meta["utility_seed"], meta["initialization_seed"]

    import torch
    from torch.utils.data import DataLoader, Subset
    import ff_matched_reference as R
    from baselines import ff as plain_ff
    from baselines import bp as plain_bp

    cfg = R.profile_sizes(profile)
    checks = {}
    train_ds, test_ds, tr_f, va_f, te_f = plain_ff.get_data()
    _, _, tr_b, va_b, te_b = plain_bp.datasets_and_indices()
    checks["split_ff_equals_bp"] = (tr_f, va_f, te_f) == (tr_b, va_b, te_b)
    n = R.PROFILES[profile]
    tr, va, te = tr_f[:n["train"]], va_f[:n["val"]], te_f[:n["test"]]
    checks["metadata_indices_match_split"] = (meta["train_mnist_indices"] == tr
                                              and meta["validation_mnist_indices"] == va
                                              and meta["test_mnist_indices"] == te)

    streams = [TokenStream(bundle / f"Input-P{p}-0") for p in range(PARTIES)]
    try:
        # ---- initial parameters (P0) -------------------------------------------------------
        torch.manual_seed(0)
        random.seed(init_seed)
        torch.manual_seed(init_seed)
        model = plain_ff.FF(128, 2)
        init_ok = True
        for layer in model.layers:
            weight = [float(v) for v in streams[0].take(layer.in_features * layer.out_features)]
            bias = [float(v) for v in streams[0].take(layer.out_features)]
            want_w = layer.weight.detach().t().contiguous().flatten().tolist()
            init_ok &= weight == want_w and bias == layer.bias.detach().tolist()
        checks["initial_parameters_transposed_layout"] = bool(init_ok)
        checks["parameter_tokens_equal_116992"] = streams[0].count == PARAMETER_COUNT

        # BP / FF hidden-layer initialisation equality (informational, same seed)
        torch.manual_seed(init_seed)
        bp_model = plain_bp.make_model()
        torch.manual_seed(init_seed)
        ff_model = plain_ff.FF(128, 2)
        checks["info_bp_ff_hidden_init_identical"] = bool(all(
            torch.equal(bp_model[1 + 2 * i].weight, ff_model.layers[i].weight)
            and torch.equal(bp_model[1 + 2 * i].bias, ff_model.layers[i].bias) for i in range(2)))

        records_per_party = [0, 0, 0]

        def check_record(owner, image, label, record_name):
            nonlocal_ok = True
            pixels = [float(v) for v in streams[owner].take(784)]
            token = streams[owner].take(1)[0]
            nonlocal_ok &= pixels == [float(v) for v in image.flatten().tolist()]
            nonlocal_ok &= token == str(int(label)) and "." not in token
            records_per_party[owner] += 1
            return bool(nonlocal_ok)

        # ---- validation and test, owner = sample position mod 3 ---------------------------------
        for split, indices, ds in (("validation", va, train_ds), ("test", te, test_ds)):
            ok = True
            for i, index in enumerate(indices):
                image, label = ds[index]
                ok &= check_record(i % PARTIES, image, label, split)
            checks[f"{split}_order_content_ownership"] = bool(ok)

        # ---- training: the baseline's own DataLoader, 2E epochs from ONE instance ---------------
        loader = DataLoader(Subset(train_ds, tr), batch_size=cfg["batch"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed), num_workers=0)
        # MNIST-index order of the same loader (index-valued dataset) for the hash check
        index_orders = R.baseline_style_orders(tr, seed, 2 * cfg["epochs"], cfg["batch"])
        content_ok = ownership_ok = True
        for epoch in range(2 * cfg["epochs"]):
            position = 0
            batch_sizes = []
            for images, labels in loader:
                batch_sizes.append(len(labels))
                for k in range(len(labels)):
                    content_ok &= check_record(position % PARTIES, images[k], labels[k], "train")
                    position += 1
            ownership_ok &= position == len(tr) and batch_sizes == cfg["batch_sizes"]
        checks["train_ten_layer_epochs_content_and_ownership"] = bool(content_ok)
        checks["train_batch_sizes_and_epoch_length"] = bool(ownership_ok)
        checks["epoch_order_hashes_match_metadata"] = (
            [order_hash(o) for o in index_orders] == meta["layer_epoch_order_mnist_index_sha256"])
        leftovers = [s.rest() for s in streams]
        checks["all_tokens_consumed_exactly"] = leftovers == [0, 0, 0]
        counts = [s.count for s in streams]
    finally:
        for s in streams:
            s.close()

    expected = expected_counts(records_per_party)
    checks["token_counts"] = {"actual": counts, "expected": expected,
                              "metadata": list(meta["input_token_counts"].values()),
                              "pass": counts == expected == list(meta["input_token_counts"].values())}
    checks["input_sha256_match_metadata"] = all(
        sha256_file(bundle / name) == digest for name, digest in meta["sha256"].items())
    checks["no_negative_or_onehot_plaintext_files"] = sorted(p.name for p in bundle.iterdir()
                                                             if p.name.startswith("Input-")) == [
        "Input-P0-0", "Input-P1-0", "Input-P2-0"]
    import csv
    plan_rows = list(csv.DictReader((bundle / "ownership_plan.csv").open()))
    checks["ownership_plan_rows_and_owners"] = (
        len(plan_rows) == cfg["val"] + cfg["test"] + 2 * cfg["epochs"] * cfg["train"]
        and all(int(r["owner_party"]) == int(r["position"]) % PARTIES for r in plan_rows)
        and all(int(r["tokens"]) == RECORD_TOKENS for r in plan_rows))

    def passed(v):
        return v if isinstance(v, bool) else v["pass"]
    summary = {"bundle": str(bundle), "experiment_id": meta["experiment_id"], "profile": profile,
               "seed": seed, "records_per_party": records_per_party,
               "info_checks": [k for k in checks if k.startswith("info_")],
               "checks": checks,
               "all_pass": all(passed(v) for k, v in checks.items() if not k.startswith("info_"))}
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.write_summary:
        (bundle / "verification_summary.json").write_text(text + "\n")
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
