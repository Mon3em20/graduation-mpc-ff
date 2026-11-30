"""Run the complete SECURE-FF-PRESCALE-v1 MPC experiment set and write the evidence manifest.

Inputs : audit outputs (model + MNIST subset) from scripts/ff_prescale_audit.py
Output : <root>/<run-id>/  with inputs/, runs/<mode>/ (compile+party logs, timing, RSS),
         verification/, tests/, manifest.json
Steps recorded separately: input generation, compile, execution, verification, unit tests.

Usage: MP_SPDZ_ROOT=... python scripts/ff_prescale_experiment.py --run-id ID [--root DIR]
                         [--skip-tests] [--report-only]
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
EXPERIMENT_ID = "SECURE-FF-PRESCALE-v1"
EVIDENCE = ROOT / "results" / "mpc" / "ff" / "pre_scaling" / EXPERIMENT_ID
AUDIT = EVIDENCE / "audit"
MODEL = AUDIT / "ff_model_seed42.json"
IMAGES = AUDIT / "mnist_test_subset_seed42.json"
TESTS = ["tests.test_ff_prescale_reference", "tests.test_ff_prescale_program",
         "tests.test_ff_prescale_verification", "tests.test_ff_prescale_ranges"]
HASHED = [
    "mpc/programs/ff/ff_prescale.mpc", "scripts/reference/ff_prescale_reference.py",
    "scripts/prepare_ff_prescale.py", "scripts/verify/verify_ff_prescale.py",
    "scripts/run_ff_prescale.sh", "scripts/ff_prescale_experiment.py",
    "scripts/ff_prescale_audit.py", "configs/ff_prescale.yaml",
    "tests/test_ff_prescale_reference.py", "tests/test_ff_prescale_program.py",
    "tests/test_ff_prescale_verification.py", "tests/test_ff_prescale_ranges.py",
    "src/baselines/ff.py", "configs/ff.yaml", "configs/mpc.yaml",
    "mpc/programs/ff/ff_tiny.mpc",
]
# (run name, input kind, program args)
RUNS = [
    ("norm", "norm", ["norm", "diag"]),
    ("normbench_v0", "norm", ["normbench", "v0"]),
    ("normbench_v1", "norm", ["normbench", "v1"]),
    ("math", "math", ["math", "diag"]),
    ("negative_mapping", "negative_mapping", ["negative", "mapping", "90"]),
    ("negative_diag", "negative", ["negative", "diag", "9000"]),
    ("negative_prod", "negative", ["negative", "prod", "9000"]),
    ("forward", "forward", ["forward", "diag"]),
    ("infer", "infer", ["infer", "diag", "8"]),
    ("infer_prod", "infer", ["infer", "prod", "8"]),
]


def rel(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd, env=None, log=None):
    res = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True,
                         env=env or os.environ.copy())
    if log:
        Path(log).write_text(f"$ {' '.join(map(str, cmd))}\n{res.stdout}\n--- stderr ---\n"
                             f"{res.stderr}\nexit_status: {res.returncode}\n")
    return res


def git(*a, cwd=ROOT):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True).stdout.strip()


def parse_stats(run_dir):
    st = {}
    for line in (run_dir / "compile_stdout.log").read_text(errors="replace").splitlines():
        if line.startswith("Hash: "):
            st["bytecode_hash"] = line.split()[1]
        elif "virtual machine rounds" in line:
            word = line.split()[0]                                        # compiler ESTIMATE
            st["compiler_estimated_vm_rounds"] = int(word) if word.isdigit() else word  # may be "inf"
        elif line.startswith("Expected communication is"):
            st["compiler_expected_communication"] = line.strip()
    for line in (run_dir / "run_stdout.log").read_text(errors="replace").splitlines():
        if line.startswith("Time = ") and "run_time_seconds" not in st:
            st["run_time_seconds"] = float(line.split()[2])
        elif line.startswith("Data sent = ") and "party0_data_sent_mb" not in st:
            st["party0_data_sent_mb"] = float(line.split()[3])
            st["party0_measured_rounds"] = int(line.split("~")[1].split()[0])  # runtime-counted
        elif line.startswith("Global data sent = "):
            st["global_data_sent_mb"] = float(line.split()[4])
    ct = (run_dir / "compile_time.txt").read_text().split()
    st["compile_wall_seconds"] = float(ct[0].split("=")[1])
    st["compile_peak_rss_mb"] = int(ct[1].split("=")[1]) / 1024
    st["run_wall_seconds"] = float((run_dir / "run_time.txt").read_text().split("=")[1])
    rss = [int(x) for x in (run_dir / "rss_kb.txt").read_text().split()]
    st["party_peak_rss_mb"] = sorted(round(x / 1024, 1) for x in rss)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--root", type=Path, default=EVIDENCE / "official")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--only", nargs="*", help="run only these run names")
    args = ap.parse_args()
    mp = Path(os.environ.get("MP_SPDZ_ROOT", ""))
    if not (mp / "compile.py").exists():
        sys.exit("MP_SPDZ_ROOT must point to an MP-SPDZ installation")
    out = args.root / args.run_id
    if out.exists():
        sys.exit(f"refusing to reuse {out}")
    out.mkdir(parents=True)
    pd_before = {p.name: sha256(p) for p in sorted((mp / "Player-Data").glob("Input-P*-0"))}
    manifest = {
        "experiment_id": EXPERIMENT_ID, "run_id": args.run_id,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope_note": "pre-scaling validation on public synthetic/MNIST-test fixtures with "
                      "plaintext-trained model weights; NOT Stage C completion",
        "git": {"branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"),
                "dirty_files": git("status", "--short").splitlines()},
        "source_sha256": {f: sha256(ROOT / f) for f in HASHED if (ROOT / f).exists()},
        "audit_inputs_sha256": {"model": sha256(MODEL), "images": sha256(IMAGES),
                                "audit_summary": sha256(AUDIT / "audit_summary.json")},
        "software": {"mp_spdz_commit": git("rev-parse", "HEAD", cwd=mp),
                     "mp_spdz_tag": git("describe", "--tags", cwd=mp),
                     "replicated_ring_party_sha256": sha256(mp / "replicated-ring-party.x"),
                     "python": sys.version.split()[0], "platform": platform.platform(),
                     "cpus": os.cpu_count()},
        "protocol": {"name": "Rep3 Ring", "parties": 3, "security": "semi-honest",
                     "ring_bits": 64, "fixed_point": "sfix(16,31)", "compile_flags": "-M -E ring"},
        "runs": {}, "inputs": {}, "tests": {},
    }
    env = os.environ.copy()
    for name, kind, pargs in RUNS:
        if args.only and name not in args.only:
            continue
        idir = out / "inputs" / kind
        if not idir.exists():
            cmd = [sys.executable, "scripts/prepare_ff_prescale.py", "--output-dir", idir, "--mode", kind]
            if kind in ("forward", "infer"):
                cmd += ["--model", MODEL, "--images", IMAGES]
            r = run(cmd)
            assert r.returncode == 0, r.stderr
            manifest["inputs"][kind] = json.loads((idir / "metadata.json").read_text())
        rdir = out / "runs" / name
        r = run(["bash", "scripts/run_ff_prescale.sh", idir, rdir, *pargs], env=env)
        rec = {"program_args": pargs, "input_kind": kind, "exit_status": r.returncode,
               "dir": rel(rdir)}
        if (rdir / "command.txt").exists():
            lines = (rdir / "command.txt").read_text().splitlines()
            rec["compile_command"] = next(l for l in lines if l.startswith("compile_command"))
            rec["run_command"] = next(l for l in lines if l.startswith("run_command"))
        if r.returncode == 0:
            rec["stats"] = parse_stats(rdir)
            meta = manifest["inputs"][kind]
            rec["input_hashes_match_metadata"] = all(
                sha256(idir / n) == d for n, d in meta["sha256"].items())
            rec["source_and_inputs_same_experiment"] = (
                meta["experiment_id"] == EXPERIMENT_ID
                and EXPERIMENT_ID in (ROOT / "mpc/programs/ff/ff_prescale.mpc").read_text())
            rec["input_token_counts"] = meta["token_counts"]
        manifest["runs"][name] = rec

    if all(v["exit_status"] == 0 for v in manifest["runs"].values()):
        vdir = out / "verification"
        vdir.mkdir()
        cmd = [sys.executable, "scripts/verify/verify_ff_prescale.py", "--run-dir", out / "runs",
               "--model", MODEL, "--images", IMAGES, "--json-out", vdir / "verification.json"]
        if args.report_only:
            cmd.append("--report-only")
        r = run(cmd, log=vdir / "verification.txt")
        rows = json.loads((vdir / "verification.json").read_text())
        manifest["verification"] = {
            "command": " ".join(map(str, cmd)), "exit_status": r.returncode, "tests": len(rows),
            "failed": [x["test_id"] for x in rows if not x["passed"]],
            "report": rel((vdir / "verification.json"))}

    if not args.skip_tests:
        tdir = out / "tests"
        tdir.mkdir()
        venv = Path.home() / "venvs" / "mp-spdz-ml" / "bin" / "python"
        e = dict(env, MP_SPDZ_ROOT=str(mp))
        plan = [("prescale_system_python", [sys.executable, "-m", "unittest", *TESTS])]
        if venv.exists():
            plan += [("prescale_torch_venv", [venv, "-m", "unittest", *TESTS]),
                     ("full_suite_torch_venv", [venv, "-m", "unittest", "discover", "-s", "tests"])]
        for label, cmd in plan:
            r = run(cmd, env=e, log=tdir / f"{label}.log")
            summary = [l for l in r.stderr.splitlines() if l.startswith(("Ran ", "OK", "FAILED"))]
            manifest["tests"][label] = {"command": " ".join(map(str, cmd)),
                                        "exit_status": r.returncode, "summary": summary,
                                        "log": rel((tdir / f"{label}.log"))}
    pd_after = {p.name: sha256(p) for p in sorted((mp / "Player-Data").glob("Input-P*-0"))}
    manifest["player_data_unmodified"] = {"before": pd_before, "after": pd_after,
                                          "identical": pd_before == pd_after}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"run_dir": str(out), "exit": {k: v["exit_status"] for k, v in manifest["runs"].items()},
                      "verification_failed": manifest.get("verification", {}).get("failed"),
                      "player_data_identical": pd_before == pd_after}, indent=1))


if __name__ == "__main__":
    main()
