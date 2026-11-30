"""Run the complete Secure FF Tiny experiment and write an evidence manifest.

Steps (each separately recorded, none implied by another):
  1. generate deterministic inputs (components + train) and hash them;
  2. compile + run  components, train diag, train prod  under Rep3 Ring;
  3. verify the diagnostics against the independent Python reference;
  4. run the unit-test commands;
  5. write manifest.json (hashes, versions, commands, outcomes, log paths).

Usage: MP_SPDZ_ROOT=... python scripts/ff_tiny_experiment.py [--run-id ID]
Output: results/mpc/ff/tiny/SECURE-FF-TINY-v1/<run-id>/   (must not exist)
Player-Data is only hashed (before/after) to prove it was not modified.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "SECURE-FF-TINY-v1"
TINY_TESTS = ["tests.test_ff_tiny_reference", "tests.test_ff_tiny_program",
              "tests.test_ff_tiny_verification"]
HASHED_FILES = [
    "mpc/programs/ff/ff_tiny.mpc", "scripts/reference/ff_tiny_reference.py",
    "scripts/prepare_ff_tiny.py", "scripts/verify/verify_ff_tiny.py",
    "scripts/run_ff_tiny.sh", "scripts/ff_tiny_experiment.py",
    "tests/test_ff_tiny_reference.py", "tests/test_ff_tiny_program.py",
    "tests/test_ff_tiny_verification.py", "src/baselines/ff.py",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd, cwd=ROOT, env=None, log=None):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                            env=env or os.environ.copy())
    if log:
        Path(log).write_text(f"$ {' '.join(map(str, cmd))}\n{result.stdout}\n"
                             f"--- stderr ---\n{result.stderr}\n"
                             f"exit_status: {result.returncode}\n")
    return result


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def parse_stats(stdout_path):
    stats = {}
    for line in Path(stdout_path).read_text(errors="replace").splitlines():
        if line.startswith("Time = ") and "time" not in stats:
            stats["time_seconds"] = float(line.split()[2])
        elif line.startswith("Data sent = ") and "party0_data_sent_mb" not in stats:
            stats["party0_data_sent_mb"] = float(line.split()[3])
            stats["party0_rounds"] = int(line.split("~")[1].split()[0])
        elif line.startswith("Global data sent = "):
            stats["global_data_sent_mb"] = float(line.split()[4])
        elif line.startswith("Hash: "):
            stats["bytecode_hash"] = line.split()[1]
        elif line.startswith("Expected communication is"):
            stats["compiler_expected_communication"] = line.strip()
        elif "virtual machine rounds" in line:
            stats["compiler_vm_rounds"] = int(line.split()[0])
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=datetime.datetime.now(
        datetime.timezone.utc).strftime("official_%Y%m%d_%H%M%S"))
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    mp_root = Path(os.environ.get("MP_SPDZ_ROOT", ""))
    if not (mp_root / "Scripts" / "compile-run.py").exists():
        sys.exit("MP_SPDZ_ROOT must point to an MP-SPDZ installation")
    out = ROOT / "results" / "mpc" / "ff" / "tiny" / EXPERIMENT_ID / args.run_id
    if out.exists():
        sys.exit(f"refusing to reuse {out}")
    out.mkdir(parents=True)

    player_files = sorted((mp_root / "Player-Data").glob("Input-P*-0"))
    player_before = {p.name: sha256(p) for p in player_files}

    manifest = {
        "experiment_id": EXPERIMENT_ID, "run_id": args.run_id,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope_note": "synthetic tiny correctness fixture; negatives supplied by "
                      "party 2; NOT Stage C completion",
        "git": {"branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"),
                "dirty_files": git("status", "--short").splitlines()},
        "source_sha256": {f: sha256(ROOT / f) for f in HASHED_FILES},
        "config_sha256": {f: sha256(ROOT / f) for f in
                          ("configs/ff_tiny.yaml", "configs/mpc.yaml", "configs/ff.yaml")},
        "software": {
            "mp_spdz_commit": git_c(mp_root, "rev-parse", "HEAD"),
            "mp_spdz_tag": git_c(mp_root, "describe", "--tags"),
            "replicated_ring_party_sha256": sha256(mp_root / "replicated-ring-party.x"),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "cpus": os.cpu_count(),
        },
        "protocol": {"name": "Rep3 Ring", "parties": 3, "security": "semi-honest",
                     "ring_bits": 64, "fixed_point": "sfix(16,31)",
                     "compile_flags": "-M -E ring"},
        "runs": {}, "tests": {},
    }

    env = os.environ.copy()
    for mode, extra in (("components", []), ("train", ["diag"]), ("train", ["prod"])):
        name = mode if not extra else f"{mode}_{extra[0]}"
        input_mode = "components" if mode == "components" else "train"
        input_dir = out / "inputs" / input_mode
        if not input_dir.exists():
            res = run([sys.executable, "scripts/prepare_ff_tiny.py", "--output-dir",
                       input_dir, "--mode", input_mode])
            assert res.returncode == 0, res.stderr
            manifest.setdefault("inputs", {})[input_mode] = json.loads(
                (input_dir / "metadata.json").read_text())
        run_dir = out / "runs" / name
        res = run(["bash", "scripts/run_ff_tiny.sh", input_dir, run_dir, mode, *extra],
                  env=env)
        record = {"exit_status": res.returncode, "dir": str(run_dir.relative_to(ROOT)),
                  "stdout_log": str((run_dir / "run_stdout.log").relative_to(ROOT)),
                  "stderr_log": str((run_dir / "run_stderr.log").relative_to(ROOT)),
                  "party_logs": [str((run_dir / f"party{p}.log").relative_to(ROOT))
                                 for p in range(3)],
                  "command_file": str((run_dir / "command.txt").relative_to(ROOT)),
                  "command": (run_dir / "command.txt").read_text().splitlines()[2]
                  if (run_dir / "command.txt").exists() else None}
        if res.returncode == 0:
            record["stats"] = parse_stats(run_dir / "run_stdout.log")
            # Source and input bundle must name the same experiment ID, and the
            # input bundle's recorded hashes must still match the files on disk.
            meta = manifest["inputs"][input_mode]
            record["source_input_same_experiment"] = (
                meta["experiment_id"] == EXPERIMENT_ID
                and EXPERIMENT_ID in (ROOT / "mpc/programs/ff/ff_tiny.mpc").read_text())
            record["input_hashes_match_metadata"] = all(
                sha256(input_dir / name) == digest for name, digest in meta["sha256"].items())
            record["input_token_counts"] = meta["token_counts"]
        manifest["runs"][name] = record

    if all(r["exit_status"] == 0 for r in manifest["runs"].values()):
        runs = out / "runs"
        vdir = out / "verification"
        vdir.mkdir()
        cmd = [sys.executable, "scripts/verify/verify_ff_tiny.py",
               "--train-log", runs / "train_diag" / "run_stdout.log",
               "--components-log", runs / "components" / "run_stdout.log",
               "--prod-log", runs / "train_prod" / "run_stdout.log",
               "--json-out", vdir / "verification.json"]
        res = run(cmd, log=vdir / "verification.txt")
        report = json.loads((vdir / "verification.json").read_text())
        manifest["verification"] = {
            "command": " ".join(map(str, cmd)), "exit_status": res.returncode,
            "tests": len(report), "failed": [r["test_id"] for r in report if not r["passed"]],
            "report": str((vdir / "verification.json").relative_to(ROOT)),
            "table": str((vdir / "verification.txt").relative_to(ROOT))}

    if not args.skip_tests:
        tdir = out / "tests"
        tdir.mkdir()
        venv_python = Path.home() / "venvs" / "mp-spdz-ml" / "bin" / "python"
        plan = [("tiny_system_python", [sys.executable, "-m", "unittest", *TINY_TESTS], env)]
        plan[0][2]["MP_SPDZ_ROOT"] = str(mp_root)
        if venv_python.exists():
            plan += [("tiny_torch_venv", [str(venv_python), "-m", "unittest", *TINY_TESTS], env),
                     ("full_suite_torch_venv",
                      [str(venv_python), "-m", "unittest", "discover", "-s", "tests"], env)]
        for label, cmd, e in plan:
            res = run(cmd, env=e, log=tdir / f"{label}.log")
            last = [l for l in res.stderr.splitlines() if l.strip()
                    and (l.startswith("Ran ") or l.startswith(("OK", "FAILED")))]
            manifest["tests"][label] = {
                "command": " ".join(map(str, cmd)), "exit_status": res.returncode,
                "summary": last, "log": str((tdir / f"{label}.log").relative_to(ROOT))}

    player_after = {p.name: sha256(p) for p in sorted((mp_root / "Player-Data").glob("Input-P*-0"))}
    manifest["player_data_unmodified"] = {"before": player_before, "after": player_after,
                                          "identical": player_before == player_after}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"run_dir": str(out), "runs": {k: v["exit_status"] for k, v in
                      manifest["runs"].items()}, "verification": manifest.get("verification", {}).get("failed"),
                      "player_data_identical": player_before == player_after}, indent=2))


def git_c(path, *args):
    return subprocess.run(["git", *args], cwd=path, capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    main()
