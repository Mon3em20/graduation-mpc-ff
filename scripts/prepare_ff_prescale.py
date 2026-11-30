"""Deterministic isolated input bundles for SECURE-FF-PRESCALE-v1 (never touches Player-Data).

Modes (see mpc/programs/ff/ff_prescale.mpc for the consumption order):
  norm | math | negative_mapping | negative | forward | infer
`forward` / `infer` need --model (ff_model_seed*.json) and --images
(mnist_test_subset_seed*.json) written by scripts/ff_prescale_audit.py.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
from secure_bp_input import input_hashes, write_values  # noqa: E402
import ff_prescale_reference as REF  # noqa: E402

PARTIES = 3
FORWARD_OFFSETS = (3, 7)       # public synthetic offsets used for the 2 supplied negatives
INFER_K = 8


def flat(m):
    return [v for row in m for v in row]


def build(mode, model=None, images=None):
    """Return (per-party list of token lines, program args, metadata)."""
    if mode == "norm":
        return [[], [], [flat([r for _, r in REF.NORM_CASES])]], ["norm", "diag"], {}
    if mode == "math":
        return [[REF.SOFTPLUS_GRID], [REF.RSQRT_GRID], [flat(REF.ARGMAX_ROWS)]], ["math", "diag"], {}
    if mode == "negative_mapping":
        return ([[[float(v) for v in REF.MAPPING_Y]], [[float(v) for v in REF.MAPPING_R]], []],
                ["negative", "mapping", str(len(REF.MAPPING_Y))], {})
    if mode == "negative":
        n = REF.N_RANDOM
        return [[[float(v) for v in REF.RANDOM_Y]], [], []], ["negative", "diag", str(n)], {}
    model = json.loads(Path(model).read_text())
    images = json.loads(Path(images).read_text())
    params = [flat(model["W1"]), model["b1"], flat(model["W2"]), model["b2"]]
    if mode == "forward":
        rows = []
        for k in range(2):
            rows.append(REF.add_label(images["images"][k], images["labels"][k]))
        for k, r in enumerate(FORWARD_OFFSETS):
            rows.append(REF.add_label(images["images"][k],
                                      REF.negative_label(images["labels"][k], r)))
        return ([params, [flat(rows)], []], ["forward", "diag"],
                {"image_indices": images["indices"][:2], "labels": images["labels"][:2],
                 "negative_offsets": list(FORWARD_OFFSETS)})
    if mode == "infer":
        sel = images["images"][:INFER_K]
        return ([params, [flat(sel)], []], ["infer", "diag", str(INFER_K)],
                {"image_indices": images["indices"][:INFER_K], "labels": images["labels"][:INFER_K]})
    raise SystemExit(f"unknown mode {mode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--images", type=Path)
    args = parser.parse_args()
    out = args.output_dir
    if any(out.glob("Input-P*-0")):
        sys.exit(f"refusing to overwrite existing inputs in {out}")
    out.mkdir(parents=True, exist_ok=True)
    per_party, program_args, extra = build(args.mode, args.model, args.images)
    streams = [(out / f"Input-P{p}-0").open("w") for p in range(PARTIES)]
    try:
        for party, tensors in enumerate(per_party):
            for values in tensors:
                if args.mode.startswith("negative"):      # sint inputs are integers
                    streams[party].write(" ".join(str(int(v)) for v in values) + "\n")
                else:
                    write_values(streams, party, values)
    finally:
        for s in streams:
            s.close()
    counts = [len((out / f"Input-P{p}-0").read_text().split()) for p in range(PARTIES)]
    meta = {"experiment_id": "SECURE-FF-PRESCALE-v1", "mode": args.mode,
            "program_args": program_args, "token_counts": counts,
            "sha256": input_hashes(out), **extra}
    for key, path in (("model_sha256", args.model), ("images_sha256", args.images)):
        if path:
            meta[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
