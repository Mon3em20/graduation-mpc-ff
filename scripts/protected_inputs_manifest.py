"""Snapshot of the protected MP-SPDZ input files (existence, size, mtime) as unambiguous JSON.

Used by scripts/run_secure_ff_matched.sh before and after a run (format `protected-inputs-v1`) and by
scripts/verify/verify_secure_ff_matched.py (H13).  It only calls os.stat: file CONTENTS are never read and
nothing is written inside the inspected directory.

  python3 scripts/protected_inputs_manifest.py <Player-Data dir> <output.json>
"""
import json
import os
import sys
from pathlib import Path

FORMAT = "protected-inputs-v1"
PROTECTED = ("Input-P0-0", "Input-P1-0", "Input-P2-0")


def snapshot(directory):
    directory = Path(directory)
    files = {}
    for name in PROTECTED:
        try:
            st = os.stat(directory / name)
        except FileNotFoundError:
            files[name] = {"exists": False}
            continue
        files[name] = {"exists": True, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return {"format": FORMAT, "directory": str(directory), "compared_fields": ["exists", "size", "mtime_ns"],
            "files": files}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit(__doc__)
    out = Path(argv[1])
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.write_text(json.dumps(snapshot(argv[0]), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
