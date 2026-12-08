"""Verify every run of PARITY-v2 batch 2 (scripts/run_v2_batch2.sh) against its matching bands.

  python3 scripts/verify/verify_batch2.py <TS> [--write]

Run dirs:  results/mpc/v2/full/<prog>_s<seed>_<rep>_<TS>
Bands:     seed 42 -> reference_full/bands_<key>_full.json ; seeds 43-46 -> ..._full_seed<S>.json
           (FF B_C1_C2_C3 uses the B_C2_C3 bands: C1 is an exact identity.)
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "results/mpc/v2/full"
REF = ROOT / "results/mpc/v2/reference_full"
PAT = re.compile(r"^(bp_lr[\d.]+(?:_h1)?|ff_B(?:_C1)?(?:_C2)?(?:_C3)?)_s(\d+)_(r\d)_(\d{8}_\d{6})$")


def bands_for(prog, seed):
    key = prog.replace("ff_B_C1_C2_C3", "ff_B_C2_C3")
    return REF / (f"bands_{key}_full.json" if seed == 42 else f"bands_{key}_full_seed{seed}.json")


def main():
    ts, write = sys.argv[1], "--write" in sys.argv[2:]
    dirs = sorted(d for d in FULL.glob(f"*_{ts}") if d.is_dir() and PAT.match(d.name))
    if not dirs:
        sys.exit(f"no batch-2 run dirs for {ts}")
    bad = 0
    for d in dirs:
        prog, seed, rep, _ = PAT.match(d.name).groups()
        b = bands_for(prog, int(seed))
        if not b.exists():
            print(f"MISSING BANDS {b.name} for {d.name}")
            bad += 1
            continue
        cmd = [sys.executable, str(ROOT / "scripts/verify/verify_parity_v2.py"), "--run-dir", str(d), "--bands", str(b)]
        r = subprocess.run(cmd + (["--write"] if write else []), capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["<no output>"])[-1]
        print(f"{d.name:<40} rc={r.returncode} {last}")
        bad += r.returncode != 0
    print(f"{len(dirs)} runs, {bad} not OK")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
