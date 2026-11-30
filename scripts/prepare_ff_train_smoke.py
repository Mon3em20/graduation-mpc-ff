"""Deterministic isolated input bundles for SECURE-FF-TRAIN-SMOKE-v1 (never touches Player-Data).

Modes: sampler_det | sampler_bits | sampler_dist | embed_det | embed_rand | embed_prod_{zeros,nines,mixed}
       | train   (needs --fixtures DIR and --scenario NAME, see scripts/ff_train_smoke_fixtures.py)
Consumption order is documented in mpc/programs/ff/ff_train_smoke.mpc.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
from secure_bp_input import input_hashes  # noqa: E402
import ff_train_smoke_reference as REF  # noqa: E402

PARTIES = 3


def floats(values):
    return " ".join(repr(float(v)) for v in values)


def ints(values):
    return " ".join(str(int(v)) for v in values)


def flat(m):
    return [v for row in m for v in row]


def build(mode, fixtures=None, scenario=None):
    """Return (per-party list of lines, program args)."""
    if mode == "sampler_det":
        cases = REF.det_cases()
        lines = [ints(l) for l in REF.det_input_lines(cases)]
        return [lines, [], []], ["sampler", "det", str(len(cases))]
    if mode == "sampler_bits":
        return [[], [], []], ["sampler", "bits", str(SAMPLER_BITS_N)]
    if mode == "sampler_dist":
        return [[], [], []], ["sampler", "dist", str(SAMPLER_DIST_N)]
    if mode == "embed_det":
        return ([[ints(REF.EMBED_Y)], [floats(flat(REF.EMBED_IMAGES))], [ints(REF.EMBED_R)]],
                ["embed", "det", "90"])
    if mode == "embed_rand":
        return [[ints(REF.EMBED_Y)], [floats(flat(REF.EMBED_IMAGES))], []], ["embed", "rand", "90"]
    if mode.startswith("embed_prod_"):
        labels = REF.EMBED_PROD_LABEL_PATTERNS[mode[len("embed_prod_"):]]
        return [[ints(labels)], [floats(flat(REF.EMBED_IMAGES))], []], ["embed", "prod", "90"]
    if mode == "train":
        spec = json.loads((Path(fixtures) / "scenarios.json").read_text())[scenario]
        model = json.loads((Path(fixtures) / spec["model"]).read_text())
        batch = json.loads((Path(fixtures) / "batch.json").read_text())
        n = spec["batch_size"]
        p0 = [floats(flat(model["W1"])), floats(model["b1"]), floats(flat(model["W2"])), floats(model["b2"])]
        p1 = [floats(flat(batch["images"][:n])), ints(batch["labels"][:n])]
        p2 = [ints(batch["fixed_offsets"][:n])]
        return [p0, p1, p2], spec["program_args"]
    raise SystemExit(f"unknown mode {mode}")


SAMPLER_BITS_N = 2000
SAMPLER_DIST_N = 9000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--fixtures", type=Path)
    ap.add_argument("--scenario")
    args = ap.parse_args()
    out = args.output_dir
    if any(out.glob("Input-P*-0")):
        sys.exit(f"refusing to overwrite existing inputs in {out}")
    out.mkdir(parents=True, exist_ok=True)
    per_party, program_args = build(args.mode, args.fixtures, args.scenario)
    for p in range(PARTIES):
        (out / f"Input-P{p}-0").write_text("".join(line + "\n" for line in per_party[p]))
    counts = [len((out / f"Input-P{p}-0").read_text().split()) for p in range(PARTIES)]
    meta = {"experiment_id": "SECURE-FF-TRAIN-SMOKE-v1", "mode": args.mode, "scenario": args.scenario,
            "program_args": program_args, "token_counts": counts, "sha256": input_hashes(out)}
    if args.fixtures:
        meta["fixtures_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(Path(args.fixtures).glob("*.json"))}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
