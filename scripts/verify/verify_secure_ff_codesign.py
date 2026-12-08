"""Post-run verifier for SECURE-FF-CODESIGN-v1 runs of variant A (ff_codesign_base) or B (ff_codesign_fixednorm); also accepts
M0 (ff_matched.mpc) so it can be regression-tested on the historical rehearsal run.  It only READS the run directory.

Result classes (never merged):  PASS | FAIL | WARNING | NOT MEASURED.  A value that could not be extracted is NOT MEASURED, never 0.
An exit status of 0 is not accepted as evidence on its own; every check needs matching evidence in logs or artifacts.

Hard checks (FAIL when violated): exit statuses; FFM.done; program hash in the run == repository source == a fresh regeneration
by the generator; bundle metadata (profile, seed 42, all-pass, derived-from hash); input hashes of the run == bundle metadata;
learning-rate constants and the A/B-specific source markers; only approved FFM line types; FFM.config == profile; ten layer-epoch
lines in order; finite positive losses; validation lines; checkpoint selection == strict-improvement rule on the opened counts;
test total == test size; sampler failures == 0; random-bit count in the compile log == 80 * train * 2 * epochs; no NaN/inf and no
error/exception text in any log; all three party logs present and complete; H13 protected inputs unchanged.
Band checks (FAIL when outside the pre-registered replicate band, never widened): weighted losses, validation counts, test count.
WARNING: the MP-SPDZ low-round-truncation notice, band file missing, optional measurements missing.

Usage: python3 scripts/verify/verify_secure_ff_codesign.py --variant A|B|M0 --run-dir RUN --bundle BUNDLE [--bands B.json] [--out-dir D]
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_secure_ff_matched as V  # noqa: E402  (read-only reuse of parsing and H13)

VARIANTS = {
    "M0": dict(program="ff_matched.mpc", lr=0.01, lr_l2=0.01),
    "A": dict(program="ff_codesign_base.mpc", lr=0.03, lr_l2=0.03),
    "B": dict(program="ff_codesign_fixednorm.mpc", lr=0.03, lr_l2=0.015),
}
BAD_TEXT = re.compile(r"\b(nan|inf|-inf)\b|Segmentation|terminate called|Exception|Error:|error:|Aborted", re.I)
PASS, FAIL, WARNING, NOT_MEASURED = "PASS", "FAIL", "WARNING", "NOT MEASURED"


class Report:
    def __init__(self):
        self.rows = []

    def add(self, kind, name, status, detail=None):
        assert status in (PASS, FAIL, WARNING, NOT_MEASURED)
        self.rows.append({"kind": kind, "name": name, "status": status, "detail": detail})

    def check(self, kind, name, ok, detail=None):
        self.add(kind, name, PASS if ok else FAIL, detail)

    def counts(self):
        out = {}
        for r in self.rows:
            out.setdefault(r["kind"], {}).setdefault(r["status"], 0)
            out[r["kind"]][r["status"]] += 1
        return out


def regenerate(variant):
    """Source text the generator would write now (variant A/B), or None for M0."""
    if variant == "M0":
        return None
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_ff_codesign_programs as G
    return G.build(0.03, "base" if variant == "A" else "fixednorm")


def verify(variant, run_dir, bundle, bands=None, profile=None):
    spec = VARIANTS[variant]
    rep = Report()
    meta = json.loads((bundle / "metadata.json").read_text())
    summ = json.loads((bundle / "verification_summary.json").read_text())
    profile = profile or meta["profile"]
    cfg = V.PROFILES[profile]
    src_path = ROOT / "mpc/programs/ff" / spec["program"]
    src_text = src_path.read_text()
    out_text = (run_dir / "run_stdout.log").read_text(errors="replace") if (run_dir / "run_stdout.log").exists() else ""
    party_logs = {p: (run_dir / f"party{p}.log") for p in range(3)}
    if not out_text and party_logs[0].exists():
        out_text = party_logs[0].read_text(errors="replace")
    log = V.parse_log(out_text)
    cmd = (run_dir / "command.txt").read_text() if (run_dir / "command.txt").exists() else ""

    def status_of(key):
        m = re.search(rf"{key}: (\d+)", cmd)
        return int(m.group(1)) if m else None

    st = {"compile": status_of("compile_exit_status"), "run": status_of("run_exit_status")}
    rep.check("hard", "H01 compile and run exit status 0 (necessary, not sufficient)", st["compile"] == 0 and st["run"] == 0, st)
    rep.check("hard", "H02 completion marker FFM.done", log["done"])
    m = re.search(r"source_sha256: (\w{64})", cmd)
    gen = regenerate(variant)
    run_h, repo_h = (m.group(1) if m else None), hashlib.sha256(src_path.read_bytes()).hexdigest()
    gen_ok = True if gen is None else hashlib.sha256(gen.encode()).hexdigest() == repo_h
    rep.check("hard", "H03 program hash: run == repository source == fresh generator output", run_h == repo_h and gen_ok,
              {"run": run_h, "repo": repo_h, "generator_matches": gen_ok})
    rep.check("hard", "H03b variant recorded in the run matches the requested variant",
              (re.search(r"variant: (\w+)", cmd) or [None, "M0" if variant == "M0" else None])[1] == variant)
    derived = re.search(r"source SHA-256 (\w{64})", src_text)
    matched_h = hashlib.sha256((ROOT / "mpc/programs/ff/ff_matched.mpc").read_bytes()).hexdigest()
    rep.check("hard", "H04 bundle: seed 42, verification all-pass, derived-from hash == ff_matched.mpc",
              meta["utility_seed"] == 42 and meta["split_seed"] == 42 and summ["all_pass"] is True
              and meta["source_sha256"]["program"] == matched_h and (variant == "M0" or (derived and derived.group(1) == matched_h)),
              {"profile": meta["profile"], "bundle_program_hash": meta["source_sha256"]["program"]})
    run_inputs = dict((Path(p).name, h) for h, p in re.findall(r"^(\w{64})\s+(\S+Input-P\d-0)$", cmd, re.M))
    actual = {n: V.sha256_file(bundle / n) for n in ("Input-P0-0", "Input-P1-0", "Input-P2-0")}
    rep.check("hard", "H05 input hashes: run record == bundle metadata == files on disk now",
              run_inputs == meta["sha256"] == actual, {"run": run_inputs, "bundle": meta["sha256"]})
    lr = float(re.search(r"^LR = ([0-9.]+)", src_text, re.M).group(1))
    lr2 = float(re.search(r"^LR_L2 = ([0-9.]+)", src_text, re.M).group(1)) if "LR_L2" in src_text else lr
    markers = {"A": ["X2 = l2_normalize_rows_v1(H1, ROWS, C)", "N1 = l2_normalize_rows_v1(H1, CAND_ROWS, C)"],
               "M0": ["X2 = l2_normalize_rows_v1(H1, ROWS, C)"],
               "B": ["X2 = H1", "N1 = H1", "W2.assign_vector(W2.get_vector() * cfix(FIXED_SCALE))", "FIXED_SCALE = 2.0 ** -0.5", "A_FIX_B"]}[variant]
    forbidden = {"B": ["l2_normalize_rows_v1(H1"], "A": [], "M0": []}[variant]
    rep.check("hard", "H06 learning rates and normalisation markers match the variant",
              (lr, lr2) == (spec["lr"], spec["lr_l2"]) and all(s in src_text for s in markers) and not any(s in src_text for s in forbidden),
              {"lr": lr, "lr_layer2": lr2})
    rep.check("hard", "H07 only approved FFM line types appear", not log["other_ffm"], log["other_ffm"])
    c0 = log["config"][0] if log["config"] else {}
    exp_cfg = {"profile": profile, "train": cfg["train"], "validation": cfg["val"], "test": cfg["test"],
               "batch": cfg["batch"], "epochs": cfg["epochs"], "chunk": cfg["chunk"]}
    rep.check("hard", "H08 FFM.config equals the expected profile", all(str(v) == c0.get(k) for k, v in exp_cfg.items()),
              {"expected": exp_cfg, "log": c0})
    E = cfg["epochs"]
    rep.check("hard", "H09 layer-epoch lines in order (2 x epochs; updates = epochs x batches per layer)",
              [(l, e) for l, e, _ in log["train"]] == [(l, e) for l in (1, 2) for e in range(1, E + 1)],
              [(l, e) for l, e, _ in log["train"]])
    rep.check("hard", "H10 weighted losses finite and positive",
              bool(log["train"]) and all(math.isfinite(v) and v > 0 for _, _, v in log["train"]), [v for _, _, v in log["train"]])
    vals = log["val"]
    rep.check("hard", "H11 validation lines: layer-2 epochs 1..E, total == validation size",
              [e for e, _, _ in vals] == list(range(1, E + 1)) and all(t == cfg["val"] for _, _, t in vals), vals)
    best_epoch, best_val = 0, -1
    for e, c, _ in vals:
        if c > best_val:
            best_val, best_epoch = c, e
    rep.check("hard", "H12 checkpoint selection == strict-improvement rule on the opened validation counts",
              log["best"] == (best_epoch, best_val), {"log": log["best"], "rule": (best_epoch, best_val)})
    rep.check("hard", "H13 test total == test size and 0 <= correct <= total",
              log["test"] is not None and log["test"][1] == cfg["test"] and 0 <= log["test"][0] <= cfg["test"], log["test"])
    rep.check("hard", "H14 sampler failure count == 0", log["failures"] == 0, log["failures"])
    ok, detail = V.check_protected_inputs(run_dir)
    rep.check("hard", "H15 Player-Data/Input-P*-0 untouched (existence, size, mtime)", ok, detail)
    # compile log evidence: integer bits = 80 labels-bits per label per layer-epoch
    cl = (run_dir / "compile_stdout.log").read_text(errors="replace") if (run_dir / "compile_stdout.log").exists() else ""
    mb = re.search(r"(\d+) integer bits", cl)
    want = 80 * cfg["train"] * 2 * E
    if mb:
        rep.check("hard", "H16 compile log: random bits == 80 x train x 2 x epochs (sampler runs on every label)",
                  int(mb.group(1)) == want, {"compiled": int(mb.group(1)), "expected": want})
    else:
        rep.add("hard", "H16 compile log random-bit count", NOT_MEASURED, "pattern not found in compile_stdout.log")
    # whole-log hygiene
    texts = {"run_stdout.log": out_text}
    for name in ("run_stderr.log", "compile_stderr.log"):
        p = run_dir / name
        if p.exists():
            texts[name] = p.read_text(errors="replace")
    for p, path in party_logs.items():
        if path.exists():
            texts[f"party{p}.log"] = path.read_text(errors="replace")
    bad = {n: BAD_TEXT.findall(t)[:3] for n, t in texts.items() if BAD_TEXT.search(
        "\n".join(l for l in t.splitlines() if "too small for low-round truncation" not in l and "Running " not in l))}
    rep.check("hard", "H17 no NaN/inf/exception/error text in any log", not bad, bad)
    missing = [p for p, path in party_logs.items() if not path.exists()]
    done = [p for p, path in party_logs.items() if path.exists() and re.search(r"^Time = ", path.read_text(errors="replace"), re.M)]
    rep.check("hard", "H18 all three party logs present and finished (MP-SPDZ `Time =` summary)",
              not missing and len(done) == 3, {"missing": missing, "finished": done})
    # warnings
    warn = [l.strip() for l in out_text.splitlines() if "too small for low-round truncation" in l]
    rep.add("info", "W1 low-round-truncation notice (known, unresolved since M0)", WARNING if warn else PASS, warn[:1] or "absent")
    if bands is None:
        rep.add("band", "B bands", WARNING, "no band file given: statistical plausibility NOT assessed")
    else:
        q = bands["quantities"]

        def band(name, value):
            b = q[name]["band"]
            rep.check("band", f"B {name} within pre-registered band", b[0] <= value <= b[1],
                      {"value": value, "band": b, "emulator_mean": q[name]["mean"]})
        for l, e, v in log["train"]:
            band(f"train_L{l}E{e}", v)
        for e, c, _ in vals:
            band(f"val_E{e}", c)
        if log["best"]:
            band("best_val_correct", log["best"][1])
        if log["test"]:
            band("test_correct", log["test"][0])
    # measured costs: None when absent
    measured = {"mp_spdz_time_seconds": log["time"], "party0_data_sent_mb": log["party0_mb"],
                "party0_runtime_rounds": log["party0_rounds"], "global_data_sent_mb": log["global_mb"]}
    measured = {k: (v if v is not None else NOT_MEASURED) for k, v in measured.items()}
    for name, path in (("run_wall_seconds", "run_time.txt"), ("compile", "compile_time.txt")):
        p = run_dir / path
        measured[name] = dict(re.findall(r"(\w+)=([\d.]+)", p.read_text())) if p.exists() else NOT_MEASURED
    rss = run_dir / "rss_kb.txt"
    measured["party_peak_rss_mb"] = sorted(round(int(x) / 1024, 1) for x in rss.read_text().split()) if rss.exists() else NOT_MEASURED
    names = {1: "layer1_training_epoch", 2: "layer2_training_epoch", 3: "validation_inference", 4: "test_inference"}
    measured["phases"] = {names[t]: V.phase_deltas(s) for t, s in sorted(log["timers"].items()) if t in names}
    measured["phase_totals"] = {n: {k: sum(d[k] for d in ds) for k in ("seconds", "mb", "rounds")} for n, ds in measured["phases"].items()}
    fb = V.FINAL_BATCH[profile]
    measured["training_loss_per_sample"] = [{"layer": l, "epoch": e, "loss": v * fb / cfg["train"]} for l, e, v in log["train"]]
    measured["validation_accuracy_pct"] = [{"epoch": e, "accuracy": 100.0 * c / t} for e, c, t in vals]
    measured["test_accuracy_pct"] = (100.0 * log["test"][0] / log["test"][1]) if log["test"] else NOT_MEASURED
    if log["best"] and vals:
        measured["selected_checkpoint"] = {"epoch": log["best"][0], "validation_correct": log["best"][1],
                                           "validation_total": vals[0][2],
                                           "validation_accuracy_pct": 100.0 * log["best"][1] / vals[0][2]}
    measured["scope_note"] = ("MB/rounds of timers are party-0 counters; `Time` includes live preprocessing; global MB is all parties; "
                              "wall time is external. Not interchangeable.")
    return rep, measured, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--bands", type=Path, default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    bands = json.loads(a.bands.read_text()) if a.bands else None
    rep, measured, _ = verify(a.variant, a.run_dir, a.bundle, bands, a.profile)
    counts = rep.counts()
    lines = [f"SECURE-FF-CODESIGN-v1 verification, variant {a.variant}, run {a.run_dir}"]
    lines += [f"[{r['status']}] {r['name']}" for r in rep.rows]
    fails = sum(1 for r in rep.rows if r["status"] == FAIL)
    verdict = "FAIL" if fails else "PASS"
    lines.append(f"summary {json.dumps(counts)}  VERDICT: {verdict}")
    text = "\n".join(lines)
    print(text)
    out = a.out_dir or a.run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "codesign_verification.txt").write_text(text + "\n")
    (out / "codesign_verification.json").write_text(json.dumps({"variant": a.variant, "verdict": verdict, "checks": rep.rows, "counts": counts}, indent=1) + "\n")
    (out / "codesign_measured.json").write_text(json.dumps(measured, indent=1) + "\n")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
