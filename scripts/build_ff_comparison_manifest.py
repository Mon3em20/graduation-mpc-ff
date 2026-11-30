"""Build the machine-readable fair-comparison manifests for SECURE-FF-MATCHED-v1 (read-only on all inputs).

Outputs (into --out-dir, which must not exist):
  data_equivalence_manifest.json : proves Plain BP, Plain FF, the Secure BP input bundle and the Secure FF
        input bundle select and encode the SAME MNIST samples (indices, image hashes, label hashes, dataset
        source, split seed, training-order equality for the five epochs both methods share)
  comparison_manifest.json       : Track A (Plain BP vs Secure BP), Track B (Plain FF vs Secure FF),
        Track C (Secure BP vs Secure FF) with the analytic work accounting; every Secure FF runtime
        field is `not_measured` until the owner performs the manual run

Usage: ~/venvs/mp-spdz-ml/bin/python scripts/build_ff_comparison_manifest.py \
         --ff-bundle results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42 \
         [--bp-bundle ~/secure-bp-runs/SECURE-BP-MATCHED-v1_seed42_corrected] --out-dir DIR
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
import ff_matched_reference as R  # noqa: E402
from verify_secure_ff_matched_inputs import TokenStream, sha256_file  # noqa: E402

DATASET_ROOT = Path.home() / "datasets" / "MNIST" / "raw"
BP_PROGRAM = ROOT / "mpc" / "programs" / "bp" / "bp_matched_matrix.mpc"
BP_PROGRAM_SHA_INTEGRITY_MANIFEST = "8134dd8d17e4338cab489c79823d1b9138487e7aab599c3c637dd6ee505583fd"
BP_INPUT_SHA_INTEGRITY_MANIFEST = {
    "Input-P0-0": "fde787c8020d23e6def405f7d4bf25768b96ce28b1b619a50447705f11fbbaf4",
    "Input-P1-0": "acc6fed99ad532899e20348587ab3f7c895e0d7e2a8683380d390534d9cf2080",
    "Input-P2-0": "c201ace19761080c0d555fbb43d21749f9742fb930b70dd0ce00aca547e47262"}


def list_hash(values):
    return hashlib.sha256("".join(f"{int(v)}\n" for v in values).encode()).hexdigest()


def float32_bytes(rows):
    import numpy as np
    return b"".join(np.asarray(r, dtype=np.float32).tobytes() for r in rows)


def hashes(images, labels):
    import numpy as np
    return {"image_sha256_float32": hashlib.sha256(float32_bytes(images)).hexdigest(),
            "label_sha256_uint8": hashlib.sha256(np.asarray(labels, dtype=np.uint8).tobytes()).hexdigest()}


def read_ff_bundle_records(bundle, meta):
    """(val, test, epoch-1 train) records as (images, labels) from the Secure FF bundle, global order."""
    streams = [TokenStream(bundle / f"Input-P{p}-0") for p in range(3)]
    streams[0].take(116992)
    out = {"validation": ([], []), "test": ([], []), "train_L1E1": ([], [])}
    plan = list(csv.DictReader((bundle / "ownership_plan.csv").open()))
    for row in plan:
        phase = row["phase"]
        key = phase if phase != "train" else f"train_L{row['layer']}E{row['epoch']}"
        stream = streams[int(row["owner_party"])]
        if key in out:
            out[key][0].append([float(v) for v in stream.take(784)])
            out[key][1].append(int(stream.take(1)[0]))
        else:
            stream.take(785)
    for s in streams:
        s.close()
    return out


def read_bp_bundle_records(bundle, orders_mnist):
    """(epoch-1 train, validation, test) records from the executed Secure BP bundle (read-only).
    Record = 784 pixels + 10 one-hot floats; owner = position mod 3; five epochs precede validation/test."""
    streams = [TokenStream(bundle / f"Input-P{p}-0") for p in range(3)]
    streams[0].take(118282)
    out = {"train_E1": ([], []), "validation": ([], []), "test": ([], [])}
    for epoch in range(5):
        for g in range(5000):
            stream = streams[g % 3]
            if epoch == 0:
                out["train_E1"][0].append([float(v) for v in stream.take(784)])
                onehot = [float(v) for v in stream.take(10)]
                out["train_E1"][1].append(onehot.index(1.0))
            else:
                stream.take(794)
    for split, n in (("validation", 1000), ("test", 1000)):
        for i in range(n):
            stream = streams[i % 3]
            out[split][0].append([float(v) for v in stream.take(784)])
            onehot = [float(v) for v in stream.take(10)]
            out[split][1].append(onehot.index(1.0))
    leftover = [s.rest() for s in streams]
    for s in streams:
        s.close()
    return out, leftover


def count_parameters():
    import torch
    from baselines.bp import make_model
    from baselines.ff import FF
    torch.manual_seed(42)
    bp = sum(p.numel() for p in make_model().parameters())
    ff = sum(p.numel() for p in FF(128, 2).parameters())
    return bp, ff


def work_accounting():
    """Analytic counts (arithmetic on the configured schedules -- NOT measurements)."""
    train, batch, epochs, val, test = 5000, 128, 5, 1000, 1000
    bp = {"epochs": epochs, "updates": 40 * epochs, "training_sample_presentations": train * epochs,
          "positive_presentations": train * epochs, "negative_presentations": 0,
          "network_forward_row_passes_training": train * epochs,
          "network_backward_row_passes_training": train * epochs,
          "evaluation_forward_rows": val + test,
          "evaluation_note": "one network forward per validation/test sample"}
    layer_epochs = 2 * epochs
    ff = {"layer_epochs": layer_epochs, "updates_per_layer": 40 * epochs, "updates": 40 * epochs * 2,
          "training_sample_presentations": train * layer_epochs * 2,
          "positive_presentations": train * layer_epochs, "negative_presentations": train * layer_epochs,
          "layer1_row_forwards_training": train * layer_epochs * 2,
          "layer1_row_forwards_phase1_trained": train * epochs * 2,
          "layer1_row_forwards_phase2_frozen": train * epochs * 2,
          "layer2_row_forwards_training": train * epochs * 2,
          "normalization_row_operations_training": train * epochs * 2,
          "secure_negative_label_generations": train * layer_epochs,
          "inference_candidate_rows_validation": 10 * val * epochs,
          "inference_candidate_rows_test": 10 * test,
          "inference_note": "each candidate row = layer-1 forward + normalization + layer-2 forward",
          "validation_evaluations": epochs, "test_evaluations": 1}
    return {"kind": "analytic counts from the configured schedules, not measurements", "plain_and_secure_bp": bp,
            "plain_and_secure_ff": ff}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff-bundle", type=Path, required=True)
    ap.add_argument("--bp-bundle", type=Path, default=Path.home() / "secure-bp-runs" /
                    "SECURE-BP-MATCHED-v1_seed42_corrected")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--measured-run", type=Path, default=None,
                    help="verified Secure FF run directory (secure_ff_measured.json + verification.json); "
                         "when given, Track B/C reference the measured single run instead of `not_measured`")
    args = ap.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"refusing to reuse {args.out_dir}")
    args.out_dir.mkdir(parents=True)

    from baselines import bp as plain_bp
    from baselines import ff as plain_ff
    import torchvision
    train_ds, test_ds, tr_b, va_b, te_b = plain_bp.datasets_and_indices()
    _, _, tr_f, va_f, te_f = plain_ff.get_data()
    ff_meta = json.loads((args.ff_bundle / "metadata.json").read_text())
    assert ff_meta["profile"] == "full"
    data = {"train": R.image_label_arrays(train_ds, tr_b), "validation": R.image_label_arrays(train_ds, va_b),
            "test": R.image_label_arrays(test_ds, te_b)}
    split = {"plain_bp": (tr_b, va_b, te_b), "plain_ff": (tr_f, va_f, te_f),
             "secure_ff_bundle": (ff_meta["train_mnist_indices"], ff_meta["validation_mnist_indices"],
                                  ff_meta["test_mnist_indices"])}
    checks = {}
    split_info = {}
    for name, (tr, va, te) in split.items():
        split_info[name] = {"train": {"n": len(tr), "indices_sha256": list_hash(tr)},
                            "validation": {"n": len(va), "indices_sha256": list_hash(va)},
                            "test": {"n": len(te), "indices_sha256": list_hash(te)}}
    checks["indices_plain_bp_eq_plain_ff"] = split["plain_bp"] == split["plain_ff"]
    checks["indices_plain_bp_eq_secure_ff_bundle"] = split["plain_bp"] == split["secure_ff_bundle"]
    checks["train_val_test_disjoint_and_sizes"] = (
        not set(tr_b) & set(va_b) and (len(tr_b), len(va_b), len(te_b)) == (5000, 1000, 1000)
        and len(set(te_b)) == 1000)

    ds_hash = {k: hashes(*v) for k, v in data.items()}
    ff_records = read_ff_bundle_records(args.ff_bundle, ff_meta)
    orders = R.baseline_style_orders(tr_b, 42, 10, 128)
    pos_of = {index: i for i, index in enumerate(tr_b)}
    epoch1_images = [data["train"][0][pos_of[i]] for i in orders[0]]
    epoch1_labels = [data["train"][1][pos_of[i]] for i in orders[0]]
    ds_epoch1 = hashes(epoch1_images, epoch1_labels)
    ff_hash = {"validation": hashes(*ff_records["validation"]), "test": hashes(*ff_records["test"]),
               "train_L1E1": hashes(*ff_records["train_L1E1"])}
    checks["secure_ff_bundle_validation_records_eq_dataset"] = ff_hash["validation"] == ds_hash["validation"]
    checks["secure_ff_bundle_test_records_eq_dataset"] = ff_hash["test"] == ds_hash["test"]
    checks["secure_ff_bundle_train_epoch1_records_eq_dataset"] = ff_hash["train_L1E1"] == ds_epoch1

    bp_section = {"available": args.bp_bundle.exists()}
    if args.bp_bundle.exists():
        bp_meta = json.loads((args.bp_bundle / "metadata.json").read_text())
        recs, leftover = read_bp_bundle_records(args.bp_bundle, orders)
        bp_hash = {"validation": hashes(*recs["validation"]), "test": hashes(*recs["test"]),
                   "train_E1": hashes(*recs["train_E1"])}
        bp_orders = [list_hash(o) for o in R.baseline_style_orders(tr_b, 42, 5, 128)]
        bp_section.update({
            "bundle": str(args.bp_bundle), "experiment_id": bp_meta["experiment_id"],
            "input_sha256_current": {n: sha256_file(args.bp_bundle / n) for n in BP_INPUT_SHA_INTEGRITY_MANIFEST},
            "record_hashes": bp_hash, "epoch_order_hashes_metadata": bp_meta["epoch_order_mnist_index_sha256"],
            "all_tokens_consumed": leftover == [0, 0, 0]})
        checks["secure_bp_bundle_input_sha256_eq_integrity_manifest"] = (
            bp_section["input_sha256_current"] == BP_INPUT_SHA_INTEGRITY_MANIFEST)
        checks["secure_bp_bundle_validation_records_eq_dataset"] = bp_hash["validation"] == ds_hash["validation"]
        checks["secure_bp_bundle_test_records_eq_dataset"] = bp_hash["test"] == ds_hash["test"]
        checks["secure_bp_bundle_train_epoch1_records_eq_dataset"] = bp_hash["train_E1"] == ds_epoch1
        checks["secure_bp_epochs_1_5_order_hashes_eq_secure_ff_layer1_epochs_1_5"] = (
            bp_meta["epoch_order_mnist_index_sha256"] == ff_meta["layer_epoch_order_mnist_index_sha256"][:5]
            == bp_orders)
        checks["secure_bp_and_secure_ff_epoch1_records_identical"] = (
            bp_hash["train_E1"] == ff_hash["train_L1E1"] and bp_hash["validation"] == ff_hash["validation"]
            and bp_hash["test"] == ff_hash["test"])
        checks["secure_bp_program_sha256_eq_integrity_manifest"] = (
            sha256_file(BP_PROGRAM) == BP_PROGRAM_SHA_INTEGRITY_MANIFEST)

    raw = {p.name: sha256_file(p) for p in sorted(DATASET_ROOT.glob("*")) if not p.name.endswith(".gz")}
    bp_params, ff_params = count_parameters()
    checks["parameter_counts_118282_116992_diff_1290"] = (bp_params, ff_params) == (118282, 116992) and (
        bp_params - ff_params == 128 * 10 + 10)
    import torch
    equiv = {
        "kind": "data equivalence between Plain BP, Plain FF, Secure BP bundle and Secure FF bundle",
        "dataset": {"name": "MNIST", "source": "torchvision.datasets.MNIST, download=False, root ~/datasets",
                    "torchvision": torchvision.__version__, "torch": torch.__version__,
                    "raw_file_sha256": raw, "transform": "ToTensor (float32 k/255), flatten 784",
                    "second_download": False},
        "split": {"policy": "src.baselines.bp.datasets_and_indices; src.baselines.ff.get_data is identical",
                  "split_seed": 42, "test_positions": "official-test permutation positions 1000:2000",
                  "per_source": split_info},
        "hashes": {"hash_rule": "sha256 over concatenated float32 little-endian pixels / uint8 labels in the "
                                "stated order",
                   "dataset_split_order": ds_hash, "dataset_epoch1_order": ds_epoch1,
                   "secure_ff_bundle": ff_hash, "secure_bp_bundle": bp_section},
        "training_order": {"shared_seed": 42,
                           "statement": "Secure BP epochs 1-5 and Secure FF layer-1 epochs 1-5 use the same "
                                        "DataLoader construction and seed, so their epoch orders coincide; Secure FF "
                                        "layer-2 epochs 6-10 continue the same generator (no restart)",
                           "secure_ff_layer_epoch_hashes": ff_meta["layer_epoch_order_mnist_index_sha256"]},
        "parameter_counts": {"bp_784_128_128_10": bp_params, "ff_784_128_128": ff_params,
                             "difference": bp_params - ff_params,
                             "difference_explained": "BP output layer 128*10+10 = 1290"},
        "hidden_initialization": {"seed": 42, "identical_for_seed_42": checks.get("info"),
                                  "note": "see hidden_init_check below"},
        "checks": checks, "all_pass": all(checks.values())}
    # hidden-layer initialisation equality for the paired seeds
    init_eq = {}
    for seed in (42, 43, 44, 45, 46):
        torch.manual_seed(seed)
        bp_m = plain_bp.make_model()
        torch.manual_seed(seed)
        ff_m = plain_ff.FF(128, 2)
        init_eq[str(seed)] = all(torch.equal(bp_m[1 + 2 * i].weight, ff_m.layers[i].weight) and
                                 torch.equal(bp_m[1 + 2 * i].bias, ff_m.layers[i].bias) for i in range(2))
    equiv["hidden_initialization"] = {
        "identical_per_seed": init_eq,
        "note": "make_model() and FF(128, 2) create the two 128-unit Linear layers first in the same order, "
                "so torch.manual_seed(seed) gives identical hidden-layer weights and biases; the BP output "
                "layer is drawn afterwards and has no FF counterpart"}
    equiv["all_pass"] = all(checks.values()) and all(init_eq.values())
    (args.out_dir / "data_equivalence_manifest.json").write_text(json.dumps(equiv, indent=2, sort_keys=True) + "\n")

    # ---- comparison tracks -----------------------------------------------------------------------
    def csv_rows(path, **where):
        with open(path, newline="") as f:
            return [r for r in csv.DictReader(f) if all(r.get(k) == v for k, v in where.items())]

    plain_ff_row = csv_rows(ROOT / "results/baselines/ff.csv", record_type="baseline_seed_summary",
                            seed="42", repetition="1")[0]
    secure_bp_csv = csv_rows(ROOT / "docs/experimental-results/secure-bp-full-run/results.csv")
    measured_block = {"status": "not_measured", "note": "filled by verify_secure_ff_matched.py "
                      "after the owner's manual run"}
    track_b_status = "Secure FF run pending (manual)"
    if args.measured_run is not None:
        mj = json.loads((args.measured_run / "secure_ff_measured.json").read_text())
        vj = json.loads((args.measured_run / "verification.json").read_text())
        measured_block = {
            "status": "measured_single_run_seed42", "run_dir": str(args.measured_run),
            "verification": {"counts": vj["counts"], "all_pass": all(c["pass"] for c in vj["checks"]),
                             "verification_json_sha256": sha256_file(args.measured_run / "verification.json")},
            "selected_checkpoint": mj["selected_checkpoint"], "last_epoch_validation": mj["last_epoch_validation"],
            "test_accuracy_pct": mj["test_accuracy_pct"],
            "mp_spdz_time_seconds": mj["mp_spdz_time_seconds"], "party0_data_sent_mb": mj["party0_data_sent_mb"],
            "global_data_sent_mb": mj["global_data_sent_mb"], "party0_runtime_rounds": mj["party0_runtime_rounds"],
            "party_peak_rss_mb": mj["party_peak_rss_mb"], "compile": mj["compile"],
            "run_wall_seconds": mj["run_wall_seconds"], "phase_totals": mj["phase_totals"],
            "qualification": "single run, one seed; no variance estimate; not an equal-work comparison"}
        track_b_status = "Secure FF seed-42 run measured (single run)"
    comparison = {
        "experiment_id": "SECURE-FF-MATCHED-v1", "dataset_equivalence": "data_equivalence_manifest.json",
        "trackA_plain_bp_vs_secure_bp": {
            "status": "existing evidence, not re-run", "experiment_id": "SECURE-BP-MATCHED-v1",
            "program": "mpc/programs/bp/bp_matched_matrix.mpc", "program_sha256": sha256_file(BP_PROGRAM),
            "input_bundle": str(args.bp_bundle),
            "rows": [r for r in secure_bp_csv if r["method"] in ("Secure BP", "Plain BP")],
            "report": "docs/experimental-results/secure-bp-full-run/SECURE_BP_FULL_RUN_REPORT.md"},
        "trackB_plain_ff_vs_secure_ff": {
            "status": track_b_status, "plain_ff_recorded_baseline_seed42": {
                k: plain_ff_row[k] for k in ("best_validation_accuracy_pct", "final_test_all_layers_pct",
                                             "selected_layer2_epoch", "selected_inference_variant",
                                             "threshold", "trainable_parameters")},
            "independent_reference": "results/mpc/ff/matched/SECURE-FF-MATCHED-v1/reference/",
            "secure_ff_expected_bands": "results/mpc/ff/matched/SECURE-FF-MATCHED-v1/reference/"
                                        "tolerance_bands_seed42.json",
            "pairing": ["same split and images", "same architecture/hyperparameters/schedule",
                        "same L2-normalisation semantics", "same uniform incorrect-label law",
                        "same ten-candidate all-layer inference and validation checkpoint rule",
                        "NOT bit-identical negatives (protocol randomness)"]},
        "trackC_secure_bp_vs_secure_ff": {
            "common": ["MNIST 5000/1000/1000 split", "MP-SPDZ v0.4.4 113c4e47", "Rep3 Ring, 3 parties",
                       "semi-honest honest majority", "64-bit ring", "sfix(16,31)", "same host and network "
                       "(localhost) when the owner runs both on the same machine"],
            "differences": {
                "hidden_backbone": {"bp": "784-128-128", "ff": "784-128-128"},
                "output_mechanism": {"bp": "10-class output head", "ff": "10-candidate goodness"},
                "learning_rule": {"bp": "global backpropagation", "ff": "layer-local FF"},
                "optimizer": {"bp": "SGD lr 0.05", "ff": "per-layer SGD lr 0.01"},
                "batch": {"bp": "128 (+8)", "ff": "128 (+8)"},
                "schedule": {"bp": "5 network epochs", "ff": "5 epochs per hidden layer (10 layer-epochs)"},
                "parameters": {"bp": bp_params, "ff": ff_params}},
            "work": work_accounting(),
            "reporting_rules": [
                "report total cost under each method's complete baseline schedule",
                "report cost per training sample presentation, per update and per epoch/layer-epoch",
                "report time and communication to a matched accuracy target only if both learning curves "
                "reach it; otherwise report `not_reached`",
                "never describe the budgets as equal work because both use the number five",
                "keep input, preprocessing, negative generation, training, validation and test inference "
                "boundaries separate"],
            "secure_ff_measured": measured_block}}
    (args.out_dir / "comparison_manifest.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"all_pass": equiv["all_pass"], "checks": checks, "hidden_init": init_eq}, indent=2))
    return 0 if equiv["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
