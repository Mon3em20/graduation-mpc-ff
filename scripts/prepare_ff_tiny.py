"""Generate deterministic, isolated inputs for the Secure FF Tiny prototype.

Writes Input-P{0,1,2}-0 (text, one line per tensor) plus metadata.json into
--output-dir.  It never touches MP-SPDZ's Player-Data: the runtime reads the
bundle through the `-IF <output-dir>/Input` runtime option.

Consumption order is documented in mpc/programs/ff/ff_tiny.mpc.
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
import ff_tiny_reference as REF  # noqa: E402

PARTIES = 3


def flat(matrix):
    return [value for row in matrix for value in row]


def streams_for(mode):
    """Return per-party token lists in MPC consumption order."""
    fx = REF.FIXTURE
    if mode == "train":
        return [
            [flat(fx["W1"]), fx["b1"], flat(fx["W2"]), fx["b2"]],
            [flat(fx["x_pos"])],
            [flat(fx["x_neg"])],
        ]
    cf = REF.COMPONENT_FIXTURE
    return [[cf["relu_in"]], [cf["softplus_in"]], [flat(cf["norm_in"])]]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["train", "components"], required=True)
    args = parser.parse_args()
    out = args.output_dir
    if any(out.glob("Input-P*-0")):
        sys.exit(f"refusing to overwrite existing inputs in {out}")
    out.mkdir(parents=True, exist_ok=True)
    per_party = streams_for(args.mode)
    streams = [(out / f"Input-P{p}-0").open("w") for p in range(PARTIES)]
    try:
        for party, tensors in enumerate(per_party):
            for values in tensors:
                write_values(streams, party, values)
    finally:
        for stream in streams:
            stream.close()
    counts = [len((out / f"Input-P{p}-0").read_text().split()) for p in range(PARTIES)]
    metadata = {
        "experiment_id": REF.FIXTURE["experiment_id"],
        "mode": args.mode,
        "token_counts": counts,
        "ownership": {"0": "model parameters" if args.mode == "train" else "relu vector",
                      "1": "positive batch" if args.mode == "train" else "softplus grid",
                      "2": "negative batch" if args.mode == "train" else "norm rows"},
        "fixture_sha256": hashlib.sha256(json.dumps(
            [REF.FIXTURE, REF.COMPONENT_FIXTURE], sort_keys=True).encode()).hexdigest(),
        "sha256": input_hashes(out),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
