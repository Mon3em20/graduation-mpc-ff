"""Run the SECURE-FF-TRAIN-SMOKE-v1 MPC experiment set and write the evidence manifest.

Inputs : fixtures from scripts/ff_train_smoke_fixtures.py (checkpoints + one MNIST batch)
Output : <root>/<run-id>/ inputs/, runs/<name>/ (compile + party logs, timing, RSS), runs/<scenario>_reps/,
         verification/, tests/, manifest.json
Each diagnostic training scenario with supplied offsets is executed --reps times (independent real
executions of the same compiled schedule) for the unbiasedness analysis.

Usage: MP_SPDZ_ROOT=... python scripts/ff_train_smoke_experiment.py --run-id ID [--root DIR] [--reps 10]
                                  [--skip-tests] [--report-only]
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "SECURE-FF-TRAIN-SMOKE-v1"
EVIDENCE = ROOT / "results" / "mpc" / "ff" / "training_smoke" / EXPERIMENT_ID
FIXTURES = EVIDENCE / "fixtures"
VENV_PY = Path.home() / "venvs" / "mp-spdz-ml" / "bin" / "python"
TESTS = ["tests.test_ff_train_smoke_reference", "tests.test_ff_train_smoke_program",
         "tests.test_ff_train_smoke_verification"]
HASHED = [
    "mpc/programs/ff/ff_train_smoke.mpc", "scripts/reference/ff_train_smoke_reference.py",
    "scripts/prepare_ff_train_smoke.py", "scripts/verify/verify_ff_train_smoke.py",
    "scripts/run_ff_train_smoke.sh", "scripts/ff_train_smoke_experiment.py",
    "scripts/ff_train_smoke_fixtures.py", "scripts/ff_train_smoke_noise_study.py",
    "scripts/ff_train_smoke_sampler_repeat.py", "configs/ff_train_smoke.yaml",
    "tests/test_ff_train_smoke_reference.py", "tests/test_ff_train_smoke_program.py",
    "tests/test_ff_train_smoke_verification.py",
    "mpc/programs/ff/ff_prescale.mpc", "mpc/programs/ff/ff_tiny.mpc", "src/baselines/ff.py",
    "configs/ff.yaml", "configs/mpc.yaml",
]
# (run name, prepare mode, scenario or None, program args or None -> from scenarios.json)
BASIC = [
    ("sampler_det", "sampler_det", None), ("sampler_bits", "sampler_bits", None),
    ("sampler_dist", "sampler_dist", None), ("embed_det", "embed_det", None),
    ("embed_rand", "embed_rand", None), ("embed_prod_zeros", "embed_prod_zeros", None),
    ("embed_prod_nines", "embed_prod_nines", None), ("embed_prod_mixed", "embed_prod_mixed", None),
]
REP_SCENARIOS = ("S1_init_L12", "S2_late_L1", "S3_early_L2", "S4_late_L2")


def rel(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd, env=None, log=None):
    res = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True, env=env or os.environ.copy())
    if log:
        Path(log).write_text(f"$ {' '.join(map(str, cmd))}\n{res.stdout}\n--- stderr ---\n{res.stderr}\nexit_status: {res.returncode}\n")
    return res


def git(*a, cwd=ROOT):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True).stdout.strip()


def parse_stats(d):
    st = {}
    for line in (d / "compile_stdout.log").read_text(errors="replace").splitlines():
        if line.startswith("Hash: "):
            st["bytecode_hash"] = line.split()[1]
        elif "virtual machine rounds" in line:
            w = line.split()[0]
            st["compiler_estimated_vm_rounds"] = int(w) if w.isdigit() else w
        elif line.startswith("Expected communication is"):
            st["compiler_expected_communication"] = line.strip()
    for line in (d / "run_stdout.log").read_text(errors="replace").splitlines():
        if line.startswith("Time = ") and "run_time_seconds" not in st:
            st["run_time_seconds"] = float(line.split()[2])
        elif line.startswith("Data sent = ") and "party0_data_sent_mb" not in st:
            st["party0_data_sent_mb"] = float(line.split()[3])
            st["party0_measured_rounds"] = int(line.split("~")[1].split()[0])
        elif line.startswith("Global data sent = "):
            st["global_data_sent_mb"] = float(line.split()[4])
    ct = (d / "compile_time.txt").read_text().split()
    st["compile_wall_seconds"] = float(ct[0].split("=")[1])
    st["compile_peak_rss_mb"] = round(int(ct[1].split("=")[1]) / 1024, 1)
    st["run_wall_seconds"] = float((d / "run_time.txt").read_text().split("=")[1])
    st["party_peak_rss_mb"] = sorted(round(int(x) / 1024, 1) for x in (d / "rss_kb.txt").read_text().split())
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--root", type=Path, default=EVIDENCE / "official")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    mp = Path(os.environ.get("MP_SPDZ_ROOT", ""))
    if not (mp / "compile.py").exists():
        sys.exit("MP_SPDZ_ROOT must point to an MP-SPDZ installation")
    out = args.root / args.run_id
    if out.exists():
        sys.exit(f"refusing to reuse {out}")
    out.mkdir(parents=True)
    scen = json.loads((FIXTURES / "scenarios.json").read_text())
    plan = [(n, m, sc, None) for n, m, sc in BASIC] + [(n, "train", n, scen[n]["program_args"]) for n in sorted(scen)]
    pd_before = {p.name: sha256(p) for p in sorted((mp / "Player-Data").glob("Input-P*-0"))}
    manifest = {
        "experiment_id": EXPERIMENT_ID, "run_id": args.run_id,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope_note": "pre-full-training gate: one-batch layer-wise Secure FF updates on public MNIST training data; NOT Stage C completion",
        "git": {"branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"),
                "dirty_files": git("status", "--short").splitlines()},
        "source_sha256": {f: sha256(ROOT / f) for f in HASHED if (ROOT / f).exists()},
        "fixtures_sha256": {p.name: sha256(p) for p in sorted(FIXTURES.glob("*.json"))},
        "software": {"mp_spdz_commit": git("rev-parse", "HEAD", cwd=mp), "mp_spdz_tag": git("describe", "--tags", cwd=mp),
                     "replicated_ring_party_sha256": sha256(mp / "replicated-ring-party.x"),
                     "python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count()},
        "protocol": {"name": "Rep3 Ring", "parties": 3, "security": "semi-honest", "ring_bits": 64,
                     "fixed_point": "sfix(16,31)", "compile_flags": "-M -E ring"},
        "runs": {}, "inputs": {}, "tests": {},
    }
    env = os.environ.copy()
    for name, mode, scenario, _ in plan:
        idir = out / "inputs" / name
        cmd = [sys.executable, "scripts/prepare_ff_train_smoke.py", "--output-dir", idir, "--mode", mode]
        if mode == "train":
            cmd += ["--fixtures", FIXTURES, "--scenario", scenario]
        r = run(cmd)
        assert r.returncode == 0, r.stderr
        meta = json.loads((idir / "metadata.json").read_text())
        manifest["inputs"][name] = meta
        rdir = out / "runs" / name
        r = run(["bash", "scripts/run_ff_train_smoke.sh", idir, rdir, *meta["program_args"]], env=env)
        rec = {"program_args": meta["program_args"], "exit_status": r.returncode, "dir": rel(rdir)}
        if (rdir / "command.txt").exists():
            lines = (rdir / "command.txt").read_text().splitlines()
            rec["compile_command"] = next(l for l in lines if l.startswith("compile_command"))
            rec["run_command"] = next(l for l in lines if l.startswith("run_command"))
        if r.returncode == 0:
            rec["stats"] = parse_stats(rdir)
            rec["input_hashes_match_metadata"] = all(sha256(idir / n) == d for n, d in meta["sha256"].items())
            rec["source_and_inputs_same_experiment"] = (
                meta["experiment_id"] == EXPERIMENT_ID and EXPERIMENT_ID in (ROOT / "mpc/programs/ff/ff_train_smoke.mpc").read_text())
            rec["input_token_counts"] = meta["token_counts"]
            if name in REP_SCENARIOS and args.reps > 1:
                repdir = out / "runs" / f"{name}_reps"
                repdir.mkdir()
                shutil.copy(rdir / "run_stdout.log", repdir / "rep_00.log")
                schedule = "ff_train_smoke-" + "-".join(meta["program_args"])
                for k in range(1, args.reps):
                    rr = subprocess.run(["Scripts/ring.sh", schedule, "-IF", str((idir / "Input").resolve())], cwd=mp,
                                        capture_output=True, text=True, env={e: v for e, v in os.environ.items() if e != "DEBUG"})
                    (repdir / f"rep_{k:02d}.log").write_text(rr.stdout)
                    if rr.returncode != 0:
                        rec.setdefault("rep_failures", []).append(k)
                rec["reps"] = args.reps
        manifest["runs"][name] = rec

    if all(v["exit_status"] == 0 for v in manifest["runs"].values()):
        vdir = out / "verification"
        vdir.mkdir()
        cmd = [VENV_PY, "scripts/verify/verify_ff_train_smoke.py", "--run-dir", out / "runs", "--fixtures", FIXTURES,
               "--json-out", vdir / "verification.json"]
        if args.report_only:
            cmd.append("--report-only")
        r = run(cmd, log=vdir / "verification.txt")
        rows = json.loads((vdir / "verification.json").read_text())
        manifest["verification"] = {"command": " ".join(map(str, cmd)), "exit_status": r.returncode, "tests": len(rows),
                                    "failed": [x["test_id"] for x in rows if not x["passed"]],
                                    "report": rel(vdir / "verification.json")}

    if not args.skip_tests:
        tdir = out / "tests"
        tdir.mkdir()
        e = dict(env, MP_SPDZ_ROOT=str(mp))
        plan_t = [("train_smoke_system_python", [sys.executable, "-m", "unittest", *TESTS]),
                  ("train_smoke_torch_venv", [VENV_PY, "-m", "unittest", *TESTS]),
                  ("full_suite_torch_venv", [VENV_PY, "-m", "unittest", "discover", "-s", "tests"])]
        for label, cmd in plan_t:
            r = run(cmd, env=e, log=tdir / f"{label}.log")
            manifest["tests"][label] = {"command": " ".join(map(str, cmd)), "exit_status": r.returncode,
                                        "summary": [l for l in r.stderr.splitlines() if l.startswith(("Ran ", "OK", "FAILED"))],
                                        "log": rel(tdir / f"{label}.log")}
    pd_after = {p.name: sha256(p) for p in sorted((mp / "Player-Data").glob("Input-P*-0"))}
    manifest["player_data_unmodified"] = {"before": pd_before, "after": pd_after, "identical": pd_before == pd_after}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"run_dir": str(out), "exit": {k: v["exit_status"] for k, v in manifest["runs"].items()},
                      "verification_failed": manifest.get("verification", {}).get("failed"),
                      "player_data_identical": pd_before == pd_after}, indent=1))


if __name__ == "__main__":
    main()
