"""PLAINTEXT-EMULATION logic check of mpc/programs/ff/ff_matched.mpc on the `mini` profile.

NOT an MPC run and NOT evidence about MPC behaviour: MP-SPDZ's emulate.x executes the compiled bytecode in
the clear.  It checks program LOGIC that the 3-party Rep3 run will also execute: runtime loops, input
consumption order, batch/epoch indexing, final-batch handling, layer freezing, ten-candidate inference,
secret checkpoint selection and the opened-values format.

emulate.x supports one player only (`player id too large` for a runtime owner), so the check uses
  * a scratch copy of the source with the single line `owner = (start + r) % 3` replaced by `owner = 0`
    (the ownership routing is covered by verify_secure_ff_matched_inputs.py and by the identical idiom of
    the executed SECURE-BP-MATCHED run), and
  * a merged single-party bundle: the three streams re-interleaved in the global consumption order.
Production sources are never modified; nothing touches Player-Data (-IF points into the output directory);
no party process is started.

Usage: python3 scripts/ff_matched_emulation_check.py --bundle MINI_BUNDLE --out-dir NEW_DIR
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER_LINE = "        owner = (start + r) % 3\n"


def merge_bundle(bundle, out):
    """Single-party bundle: params + records in global consumption order (read from ownership_plan.csv)."""
    meta = json.loads((bundle / "metadata.json").read_text())
    import itertools
    files = [open(bundle / f"Input-P{p}-0") for p in range(3)]
    toks = [(t for line in f for t in line.split()) for f in files]
    merged = open(out / "Input-P0-0", "w")
    merged.write(" ".join(itertools.islice(toks[0], 116992)) + "\n")
    with open(bundle / "ownership_plan.csv") as plan:
        for row in csv.DictReader(plan):
            merged.write(" ".join(itertools.islice(toks[int(row["owner_party"])], 785)) + "\n")
    merged.close()
    assert all(sum(1 for _ in t) == 0 for t in toks), "bundle not fully consumed"
    for f in files:
        f.close()
    for p in (1, 2):                                     # empty streams for the other parties
        (out / f"Input-P{p}-0").write_text("")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--profile", default="mini", choices=["mini"])
    args = ap.parse_args(argv)
    args.out_dir = args.out_dir.resolve()
    args.bundle = args.bundle.resolve()
    mp = Path(os.environ.get("MP_SPDZ_ROOT", Path.home() / "MP-SPDZ"))
    if not (mp / "emulate.x").exists():
        raise SystemExit("emulate.x not built in MP_SPDZ_ROOT (make emulate.x)")
    if args.out_dir.exists():
        raise SystemExit(f"refusing to reuse {args.out_dir}")
    args.out_dir.mkdir(parents=True)
    meta = merge_bundle(args.bundle, args.out_dir)

    source = (ROOT / "mpc/programs/ff/ff_matched.mpc").read_text()
    assert source.count(OWNER_LINE) == 1
    emu_name = "ffm_emu"
    target = mp / "Programs/Source" / f"{emu_name}.mpc"
    target.write_text(source.replace(OWNER_LINE, "        owner = 0   # EMULATION ONLY\n"))
    comp = subprocess.run(["python3", "compile.py", "-M", "-R", "64", emu_name, args.profile], cwd=mp,
                          capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "DEBUG"})
    (args.out_dir / "compile.log").write_text(comp.stdout + comp.stderr)
    if comp.returncode:
        raise SystemExit(f"compile failed: {comp.returncode}")
    # run from a private cwd so emulate.x's exit-time Memory-* dumps never touch MP-SPDZ/Player-Data
    cwd = args.out_dir / "emu_cwd"
    (cwd / "Player-Data").mkdir(parents=True)
    (cwd / "Programs").symlink_to(mp / "Programs")
    run = subprocess.run([str(mp / "emulate.x"), f"{emu_name}-{args.profile}", "-IF",
                          str(args.out_dir / "Input")], cwd=cwd, capture_output=True, text=True)
    (args.out_dir / "emulate.stdout.log").write_text(run.stdout)
    (args.out_dir / "emulate.stderr.log").write_text(run.stderr)
    (args.out_dir / "README.txt").write_text(
        "PLAINTEXT emulation (emulate.x) of a scratch copy of ff_matched.mpc with owner=0 and a merged "
        "single-party input stream. Logic check only; not an MPC run.\n")
    summary = {"exit": run.returncode, "profile": args.profile,
               "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
               "lines": [l for l in run.stdout.splitlines() if l.startswith("FFM.")]}
    (args.out_dir / "emulation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(run.stdout)
    print(run.stderr[-800:], file=sys.stderr)
    return run.returncode


if __name__ == "__main__":
    sys.exit(main())
