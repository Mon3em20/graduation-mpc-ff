"""Post-run verifier for a SECURE-FF-MATCHED-v1 MPC run directory (created by
scripts/run_secure_ff_matched.sh run).  It never starts MPC; it only reads the run directory.

Hard checks (structure / logic, must all pass):
  exit statuses, completion marker, program/input hashes of the run == bundle metadata == current source,
  the opened-values vocabulary (only FFM.config/train/val/best/test/failures/done lines),
  10 layer-epoch lines in order (layer 1 epochs 1..E, layer 2 epochs 1..E), E validation lines,
  best epoch/count == the strict-improvement rule applied to the OPENED validation counts,
  test total == test size, sampler failures == 0, finite positive losses,
  H13: the three protected Player-Data/Input-P{0,1,2}-0 files exist before and after with identical size and
  mtime (structured protected_inputs_*.json, or the legacy `ls -la` manifest parsed field by field; runtime
  dumps, directory totals and padding changes cannot fail it).
Band checks (statistical plausibility, tolerances pre-registered from the plaintext emulator replicates in
  reference/tolerance_bands_seed<k>.json BEFORE the run; never changed afterwards):
  weighted loss per layer-epoch, validation correct counts, best validation count, test count.
Measured costs are EXTRACTED here (never estimated): MP-SPDZ time, party-0 data / rounds, global data,
  per-phase time/communication from the cumulative `Stopped timer` lines, external wall time, peak RSS.
A band failure is reported as FAIL (investigate); it is not an automatic proof of a bug and the band is
never widened to make a run pass.

Usage: python3 scripts/verify/verify_secure_ff_matched.py --run-dir RUN --bundle BUNDLE
           [--bands BANDS.json] [--out-dir DIR]
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {"full": dict(train=5000, val=1000, test=1000, batch=128, epochs=5, chunk=50),
            "mini": dict(train=20, val=10, test=10, batch=8, epochs=2, chunk=5)}
FINAL_BATCH = {"full": 8, "mini": 4}
ALLOWED_PREFIXES = ("FFM.config", "FFM.train", "FFM.val", "FFM.best", "FFM.test", "FFM.failures", "FFM.done")
TIMER_RE = re.compile(r"Stopped timer (\d+) at ([\d.eE+-]+) \(([\d.eE+-]+) MB, (\d+) rounds, "
                      r"([\d.eE+-]+) CPU seconds, ([\d.eE+-]+) communication seconds\)")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def parse_log(text):
    out = {"train": [], "val": [], "best": None, "test": None, "failures": None, "done": False,
           "config": [], "other_ffm": [], "timers": {}, "time": None, "party0_mb": None, "party0_rounds": None,
           "global_mb": None}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("FFM."):
            if not line.startswith(ALLOWED_PREFIXES):
                out["other_ffm"].append(line)
            elif line.startswith("FFM.config"):
                out["config"].append(kv(line))
            elif line.startswith("FFM.train"):
                d = kv(line)
                out["train"].append((int(d["layer"]), int(d["epoch"]), float(d["weighted_loss"])))
            elif line.startswith("FFM.val"):
                d = kv(line)
                out["val"].append((int(d["epoch"]), int(d["correct"]), int(d["total"])))
            elif line.startswith("FFM.best"):
                d = kv(line)
                out["best"] = (int(d["epoch"]), int(d["val_correct"]))
            elif line.startswith("FFM.test"):
                d = kv(line)
                out["test"] = (int(d["correct"]), int(d["total"]))
            elif line.startswith("FFM.failures"):
                out["failures"] = int(kv(line)["count"])
            elif line.startswith("FFM.done"):
                out["done"] = True
            continue
        m = TIMER_RE.search(line)
        if m:
            tid = int(m.group(1))
            out["timers"].setdefault(tid, []).append(
                dict(seconds=float(m.group(2)), mb=float(m.group(3)), rounds=int(m.group(4)),
                     cpu=float(m.group(5)), comm_seconds=float(m.group(6))))
            continue
        if line.startswith("Time = ") and out["time"] is None:
            out["time"] = float(line.split()[2])
        m = re.match(r"Data sent = ([\d.]+) MB in ~(\d+) rounds", line)
        if m and out["party0_mb"] is None:
            out["party0_mb"], out["party0_rounds"] = float(m.group(1)), int(m.group(2))
        m = re.match(r"Global data sent = ([\d.]+) MB", line)
        if m and out["global_mb"] is None:
            out["global_mb"] = float(m.group(1))
    return out


def phase_deltas(samples):
    """Cumulative timer samples -> per-call deltas."""
    deltas, prev = [], dict(seconds=0.0, mb=0.0, rounds=0, cpu=0.0, comm_seconds=0.0)
    for s in samples:
        deltas.append({k: s[k] - prev[k] for k in prev})
        prev = s
    return deltas


PROTECTED_INPUTS = ("Input-P0-0", "Input-P1-0", "Input-P2-0")
H13_NAME = "H13 Player-Data/Input-P*-0 untouched (existence, size, mtime); other changes listed"


def parse_ls_manifest(text):
    """Parse legacy `ls -la --time-style=full-iso` manifests FIELD BY FIELD.

    Whole-line comparison is wrong for this format: `ls` right-aligns the size column to the widest entry, so
    when any file in the directory grows by one digit (e.g. a Memory-RR dump going from 7 to 8 digits) every
    line gains a padding space and every line "changes" although no entry did (the original H13 false
    failure).  Returns {name: {"size": int, "mtime": str, "type": char}}; `total N` and blank lines are skipped."""
    entries = {}
    for line in text.splitlines():
        parts = line.split(None, 8)
        if len(parts) != 9 or parts[0][:1] not in tuple("-dlbcps") or not parts[4].isdigit():
            continue
        entries[parts[8].split(" -> ")[0]] = {"size": int(parts[4]), "mtime": " ".join(parts[5:8]),
                                              "type": parts[0][0]}
    return entries


def load_protected_snapshot(run_dir, which):
    """(source_format, {protected name: {"exists", "size", "mtime"}}, legacy entries or None) for
    `before`/`after`, or None when no manifest exists.  Prefers the structured `protected_inputs_<which>.json`
    (format protected-inputs-v1, written by scripts/protected_inputs_manifest.py); falls back to the legacy
    `player_data_manifest_<which>.txt`."""
    structured = run_dir / f"protected_inputs_{which}.json"
    legacy = run_dir / f"player_data_manifest_{which}.txt"
    entries = parse_ls_manifest(legacy.read_text()) if legacy.exists() else None
    if structured.exists():
        data = json.loads(structured.read_text())
        if data.get("format") != "protected-inputs-v1":
            return None
        files = {}
        for name in PROTECTED_INPUTS:
            f = data["files"].get(name, {"exists": False})
            files[name] = ({"exists": True, "size": f["size"], "mtime": f["mtime_ns"]} if f.get("exists")
                           else {"exists": False})
        return "protected-inputs-v1", files, entries
    if entries is not None:
        files = {name: ({"exists": True, "size": entries[name]["size"], "mtime": entries[name]["mtime"]}
                        if name in entries else {"exists": False}) for name in PROTECTED_INPUTS}
        return "legacy-ls-la", files, entries
    return None


def check_protected_inputs(run_dir):
    """H13: the three protected files exist before and after, with identical size and mtime.  Runtime dumps
    (Memory-*), directory totals and every other entry cannot make it fail; they are only listed."""
    before, after = load_protected_snapshot(run_dir, "before"), load_protected_snapshot(run_dir, "after")
    if before is None or after is None:
        return False, {"reason": "before/after manifest missing or unreadable"}
    if before[0] != after[0]:
        return False, {"reason": f"manifest formats differ: {before[0]} vs {after[0]}"}
    per_file, ok = {}, True
    for name in PROTECTED_INPUTS:
        fb, fa = before[1][name], after[1][name]
        reasons = []
        if not fb["exists"]:
            reasons.append("missing in the before-manifest (cannot establish 'untouched')")
        if not fa["exists"]:
            reasons.append("missing in the after-manifest")
        if fb["exists"] and fa["exists"]:
            if fb["size"] != fa["size"]:
                reasons.append(f"size changed {fb['size']} -> {fa['size']}")
            if fb["mtime"] != fa["mtime"]:
                reasons.append(f"mtime changed {fb['mtime']} -> {fa['mtime']}")
        per_file[name] = {"before": fb, "after": fa, "unchanged": not reasons, "reasons": reasons}
        ok &= not reasons
    other = None
    if before[2] is not None and after[2] is not None:
        names = (set(before[2]) | set(after[2])) - set(PROTECTED_INPUTS) - {".", ".."}
        other = sorted(n for n in names if before[2].get(n) != after[2].get(n))
    return ok, {"evidence_source": before[0], "compared_fields": ["exists", "size", "mtime"],
                "files": per_file, "other_entries_changed_informational": other,
                "limitation": "existence, size and mtime only; file contents are neither read nor hashed "
                              "(the run reads inputs exclusively through -IF)"}


class Report:
    def __init__(self):
        self.rows = []

    def add(self, kind, name, passed, detail):
        self.rows.append({"kind": kind, "name": name, "pass": bool(passed), "detail": detail})

    def counts(self):
        return {k: [sum(1 for r in self.rows if r["kind"] == k and r["pass"]),
                    sum(1 for r in self.rows if r["kind"] == k)] for k in ("hard", "band")}


def verify(run_dir, bundle, bands, profile=None):
    rep = Report()
    meta = json.loads((bundle / "metadata.json").read_text())
    profile = profile or meta["profile"]
    cfg = PROFILES[profile]
    stdout = run_dir / "run_stdout.log"
    text = stdout.read_text(errors="replace") if stdout.exists() else ""
    if not text and (run_dir / "party0.log").exists():
        text = (run_dir / "party0.log").read_text(errors="replace")
    log = parse_log(text)
    cmd = (run_dir / "command.txt").read_text() if (run_dir / "command.txt").exists() else ""

    def exit_status(key):
        m = re.search(rf"{key}: (\d+)", cmd)
        return int(m.group(1)) if m else None

    rep.add("hard", "H01 compile and run exit status 0",
            exit_status("compile_exit_status") == 0 and exit_status("run_exit_status") == 0,
            {"compile": exit_status("compile_exit_status"), "run": exit_status("run_exit_status")})
    rep.add("hard", "H02 completion marker FFM.done", log["done"], log["done"])
    src_hash = re.search(r"source_sha256: (\w+)", cmd)
    rep.add("hard", "H03 program hash (run) == bundle metadata == repository source",
            bool(src_hash) and src_hash.group(1) == meta["source_sha256"]["program"]
            == sha256_file(ROOT / "mpc/programs/ff/ff_matched.mpc"),
            {"run": src_hash.group(1) if src_hash else None, "bundle": meta["source_sha256"]["program"]})
    run_inputs = dict((Path(p).name, h) for h, p in re.findall(r"^(\w{64})\s+(\S+Input-P\d-0)$", cmd, re.M))
    rep.add("hard", "H04 input hashes (run) == bundle metadata",
            run_inputs == meta["sha256"], {"run": run_inputs, "bundle": meta["sha256"]})
    rep.add("hard", "H05 only approved FFM line types appear", not log["other_ffm"], log["other_ffm"])
    c0 = log["config"][0] if log["config"] else {}
    exp_cfg = {"profile": profile, "train": cfg["train"], "validation": cfg["val"], "test": cfg["test"],
               "batch": cfg["batch"], "epochs": cfg["epochs"], "chunk": cfg["chunk"]}
    rep.add("hard", "H06 FFM.config equals the expected profile",
            all(str(v) == c0.get(k) for k, v in exp_cfg.items()), {"expected": exp_cfg, "log": c0})
    E = cfg["epochs"]
    seq = [(l, e) for l in (1, 2) for e in range(1, E + 1)]
    rep.add("hard", "H07 layer-epoch lines in order (layer 1 epochs, then layer 2 epochs)",
            [(l, e) for l, e, _ in log["train"]] == seq, [(l, e) for l, e, _ in log["train"]])
    rep.add("hard", "H08 weighted losses finite and positive",
            all(math.isfinite(v) and v > 0 for _, _, v in log["train"]), [v for _, _, v in log["train"]])
    vals = log["val"]
    rep.add("hard", "H09 validation lines: layer-2 epochs 1..E, total == validation size",
            [e for e, _, _ in vals] == list(range(1, E + 1)) and all(t == cfg["val"] for _, _, t in vals),
            vals)
    best_epoch, best_val = 0, -1
    for e, c, _ in vals:
        if c > best_val:
            best_val, best_epoch = c, e
    rep.add("hard", "H10 secret checkpoint selection == strict-improvement rule on the opened counts",
            log["best"] == (best_epoch, best_val), {"log": log["best"], "rule": (best_epoch, best_val)})
    rep.add("hard", "H11 test total == test size and 0 <= correct <= total",
            log["test"] is not None and log["test"][1] == cfg["test"] and 0 <= log["test"][0] <= cfg["test"],
            log["test"])
    rep.add("hard", "H12 sampler failure count == 0", log["failures"] == 0, log["failures"])
    h13_ok, h13_detail = check_protected_inputs(run_dir)
    rep.add("hard", H13_NAME, h13_ok, h13_detail)

    # ---- pre-registered bands -----------------------------------------------------------------------
    if bands:
        q = bands["quantities"]

        def band(name, value):
            b = q[name]["band"]
            rep.add("band", f"B {name} within pre-registered band", b[0] <= value <= b[1],
                    {"value": value, "band": b, "emulator_mean": q[name]["mean"]})
        for l, e, v in log["train"]:
            band(f"train_L{l}E{e}", v)
        for e, c, _ in vals:
            band(f"val_E{e}", c)
        if log["best"]:
            band("best_val_correct", log["best"][1])
        if log["test"]:
            band("test_correct", log["test"][0])

    # ---- measured costs (extracted, never estimated) -----------------------------------------------------
    measured = {"mp_spdz_time_seconds": log["time"], "party0_data_sent_mb": log["party0_mb"],
                "party0_runtime_rounds": log["party0_rounds"], "global_data_sent_mb": log["global_mb"]}
    for name, path in (("run_wall_seconds", "run_time.txt"), ("compile", "compile_time.txt")):
        p = run_dir / path
        if p.exists():
            measured[name] = dict(re.findall(r"(\w+)=([\d.]+)", p.read_text()))
    rss = run_dir / "rss_kb.txt"
    if rss.exists():
        measured["party_peak_rss_mb"] = sorted(round(int(x) / 1024, 1) for x in rss.read_text().split())
    names = {1: "layer1_training_epoch", 2: "layer2_training_epoch", 3: "validation_inference",
             4: "test_inference"}
    measured["phases"] = {names[t]: phase_deltas(s) for t, s in sorted(log["timers"].items()) if t in names}
    measured["phase_totals"] = {n: {k: sum(d[k] for d in ds) for k in ("seconds", "mb", "rounds")}
                                for n, ds in measured["phases"].items()}
    measured["training_loss_per_sample"] = [
        {"layer": l, "epoch": e, "loss": v * FINAL_BATCH[profile] / cfg["train"]} for l, e, v in log["train"]]
    measured["validation_accuracy_pct"] = [{"epoch": e, "accuracy": 100.0 * c / t} for e, c, t in vals]
    measured["test_accuracy_pct"] = (100.0 * log["test"][0] / log["test"][1]) if log["test"] else None
    if log["best"] and vals:
        sel_epoch, sel_count = log["best"]
        total = vals[0][2]
        measured["selected_checkpoint"] = {
            "epoch": sel_epoch, "validation_correct": sel_count, "validation_total": total,
            "validation_accuracy_pct": 100.0 * sel_count / total,
            "source": "FFM.best (opened by the program; H10 verifies it equals the strict-improvement rule "
                      "applied to the opened FFM.val counts)",
            "test_accuracy_pct_at_selected_checkpoint": measured["test_accuracy_pct"]}
        last_epoch, last_count, last_total = vals[-1]
        measured["last_epoch_validation"] = {
            "epoch": last_epoch, "validation_correct": last_count, "validation_total": last_total,
            "validation_accuracy_pct": 100.0 * last_count / last_total,
            "note": "informational; NOT the selected checkpoint unless the selected epoch is the last epoch"}
    measured["log_warnings"] = [line.strip() for line in text.splitlines()
                                if "too small for low-round truncation" in line]
    measured["peak_rss_scope"] = ("party_peak_rss_mb: one value per party process (rss_kb.txt, written by the "
                                  "`prefix` /usr/bin/time wrapper around each replicated-ring-party.x); "
                                  "compile memory is reported separately under compile.compile_peak_rss_kb")
    measured["scope_note"] = ("`mp_spdz_time_seconds` is the MP-SPDZ `Time` line (includes preprocessing: the "
                              "run uses on-demand preprocessing); phase deltas come from the timer lines "
                              "(party 0, cumulative differences, MB/rounds are party-0 counters); wall time is "
                              "the external /usr/bin/time of ring.sh; none of these are interchangeable")
    return rep, measured, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--bands", type=Path, default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    bands = json.loads(args.bands.read_text()) if args.bands else None
    rep, measured, log = verify(args.run_dir, args.bundle, bands, args.profile)
    counts = rep.counts()
    lines = [f"SECURE-FF-MATCHED-v1 post-run verification of {args.run_dir}"]
    for r in rep.rows:
        lines.append(f"[{'PASS' if r['pass'] else 'FAIL'}] {r['name']}")
    lines.append(f"hard checks {counts['hard'][0]}/{counts['hard'][1]}; band checks "
                 f"{counts['band'][0]}/{counts['band'][1]}")
    text = "\n".join(lines)
    print(text)
    out = args.out_dir or args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "verification.txt").write_text(text + "\n")
    (out / "verification.json").write_text(json.dumps({"checks": rep.rows, "counts": counts}, indent=2) + "\n")
    (out / "secure_ff_measured.json").write_text(json.dumps(measured, indent=2) + "\n")
    return 0 if counts["hard"][0] == counts["hard"][1] and counts["band"][0] == counts["band"][1] else 1


if __name__ == "__main__":
    sys.exit(main())
