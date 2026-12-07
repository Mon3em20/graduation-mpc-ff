"""Verify one PARITY-v2 run directory (scripts/run_v2.sh) and extract its measurements with ONE scope for BP and FF.

  python3 scripts/verify/verify_parity_v2.py --run-dir <dir> [--bands <bands.json>] [--write]

Hard checks: compile/run exit 0, `.done` marker, three party logs finished (`Time =`), no NaN/inf/error text,
Player-Data inputs untouched (existence/size/mtime), counts in range, sampler failures 0 (FF), schedule hash recorded.
Band checks (optional): every opened quantity inside the pre-registered emulator band
(scripts/reference/parity_v2_reference.py).  Measurements: MP-SPDZ Time, party-0 MB and rounds, global MB, run wall
seconds (excludes compilation), compile seconds and RSS, per-party peak RSS, per-timer phase totals
(1 = layer-1 / BP training, 2 = layer-2 training, 3 = validation, 4 = test, 5 = checkpoint copies).
With --write: verification.json and measured.json are written into the run directory (never overwritten).
"""
import argparse
import json
import re
import sys
from pathlib import Path

BAD_TEXT = re.compile(r"\b(nan|inf|-inf)\b|Segmentation|terminate called|Exception|Error:|error:|Aborted", re.I)
TIMER = re.compile(r"Stopped timer (\d+) at ([\d.e+-]+) \(([\d.e+-]+) MB, (\d+) rounds")
PHASES = {1: "training_layer1_or_bp", 2: "training_layer2", 3: "validation", 4: "test", 5: "checkpoint_copy"}


def parse(run_dir):
    p0 = (run_dir / "party0.log").read_text(errors="replace")
    cmd = (run_dir / "command.txt").read_text()
    prog = re.search(r"^program: (\w+)", cmd, re.M).group(1)
    pre = "FFM" if prog == "ff_v2" else "BPV2"
    out = dict(program=prog, profile=re.search(r"^profile: (\w+)", cmd, re.M).group(1),
               arg=re.search(r"^arg: (\S+)", cmd, re.M).group(1), text=p0, cmd=cmd, prefix=pre)
    if prog == "ff_v2":
        out["train"] = [(int(l), int(e), float(v)) for l, e, v in
                        re.findall(r"^FFM\.train layer=(\d+) epoch=(\d+) weighted_loss=(\S+)", p0, re.M)]
        out["val"] = [(int(e), int(c), int(t)) for e, c, t in re.findall(r"^FFM\.val epoch=(\d+) correct=(\d+) total=(\d+)", p0, re.M)]
        m = re.search(r"^FFM\.test correct=(\d+) total=(\d+)", p0, re.M)
        out["test"] = (int(m.group(1)), int(m.group(2))) if m else None
        m = re.search(r"^FFM\.failures count=(\d+)", p0, re.M)
        out["failures"] = int(m.group(1)) if m else None
    else:
        out["train"] = [(int(e), float(v)) for e, v in re.findall(r"^BPV2\.train epoch=(\d+) train_loss=(\S+)", p0, re.M)]
        out["val"] = [(int(e), int(c), int(t)) for e, _, c, t in
                      re.findall(r"^BPV2\.val epoch=(\d+) loss=(\S+) correct=(\d+) total=(\d+)", p0, re.M)]
        m = re.search(r"^BPV2\.test loss=(\S+) correct=(\d+) total=(\d+)", p0, re.M)
        out["test"] = (int(m.group(2)), int(m.group(3))) if m else None
        out["test_loss"] = float(m.group(1)) if m else None
        out["failures"] = 0
    m = re.search(rf"^{pre}\.best epoch=(\d+) val_correct=(\d+)", p0, re.M)
    out["best"] = (int(m.group(1)), int(m.group(2))) if m else None
    out["done"] = re.search(rf"^{pre}\.done", p0, re.M) is not None
    g = lambda pat, f=float: (f(re.search(pat, p0, re.M).group(1)) if re.search(pat, p0, re.M) else None)  # noqa: E731
    out["time"] = g(r"^Time = ([\d.]+) seconds")
    out["party0_mb"] = g(r"^Data sent = ([\d.]+) MB")
    out["party0_rounds"] = g(r"^Data sent = [\d.]+ MB in ~(\d+) rounds", int)
    out["global_mb"] = g(r"^Global data sent = ([\d.]+) MB")
    phases = {}
    for t, s, mb, r in TIMER.findall(p0):                 # cumulative per timer -> final value = total
        phases[PHASES.get(int(t), f"timer{t}")] = dict(seconds=float(s), mb=float(mb), rounds=int(r))
    out["phases"] = phases
    return out


def verify(run_dir, bands=None):
    run_dir = Path(run_dir)
    log = parse(run_dir)
    checks = []

    def check(kind, name, ok, detail=None):
        checks.append(dict(kind=kind, name=name, status="PASS" if ok else "FAIL", detail=detail))
    cmd = log["cmd"]
    check("hard", "compile exit 0", "compile_exit_status: 0" in cmd)
    check("hard", "run exit 0", "run_exit_status: 0" in cmd)
    check("hard", "schedule hash recorded", re.search(r"^[0-9a-f]{64}  Programs/Schedules/", cmd, re.M) is not None)
    check("hard", "done marker", log["done"])
    texts = {f"party{p}.log": (run_dir / f"party{p}.log").read_text(errors="replace")
             for p in range(3) if (run_dir / f"party{p}.log").exists()}
    texts["run_stdout.log"] = (run_dir / "run_stdout.log").read_text(errors="replace")
    bad = {n: BAD_TEXT.findall("\n".join(l for l in t.splitlines()
                                         if "too small for low-round truncation" not in l and "Running " not in l))[:3]
           for n, t in texts.items()}
    bad = {k: v for k, v in bad.items() if v}
    check("hard", "no NaN/inf/error text", not bad, bad)
    finished = [p for p in range(3) if re.search(r"^Time = ", texts.get(f"party{p}.log", ""), re.M)]
    check("hard", "three party logs finished", finished == [0, 1, 2], finished)
    before = json.loads((run_dir / "protected_inputs_before.json").read_text())["files"]
    after = json.loads((run_dir / "protected_inputs_after.json").read_text())["files"]
    check("hard", "Player-Data inputs untouched", before == after)
    total = log["val"][0][2] if log["val"] else None
    check("hard", "validation counts present and in range",
          bool(log["val"]) and all(0 <= c <= t for _, c, t in log["val"]), log["val"])
    check("hard", "test count in range", log["test"] is not None and 0 <= log["test"][0] <= log["test"][1], log["test"])
    check("hard", "selected epoch has the best validation count (strict, earliest)",
          log["best"] is not None and log["val"] and
          log["best"][1] == max(c for _, c, _ in log["val"]) and
          log["best"][0] == min(e for e, c, _ in log["val"] if c == log["best"][1]), log["best"])
    check("hard", "sampler failures == 0", log["failures"] == 0, log["failures"])
    if bands:
        q = bands["quantities"]
        vals = {}
        if log["program"] == "ff_v2":
            vals.update({f"train_L{l}E{e}": v for l, e, v in log["train"]})
        else:
            vals.update({f"train_E{e}": v for e, v in log["train"]})
        vals.update({f"val_E{e}": c for e, c, _ in log["val"]})
        vals["best_val_correct"] = log["best"][1] if log["best"] else None
        vals["test_correct"] = log["test"][0] if log["test"] else None
        for name, b in q.items():
            v = vals.get(name)
            check("band", f"{name} in band", v is not None and b["band"][0] <= v <= b["band"][1],
                  dict(value=v, band=b["band"], emulator_mean=b["mean"]))
    measured = dict(program=log["program"], profile=log["profile"], arg=log["arg"],
                    mp_spdz_time_seconds=log["time"], party0_mb=log["party0_mb"], party0_rounds=log["party0_rounds"],
                    global_mb=log["global_mb"], phases=log["phases"],
                    validation_correct=[c for _, c, _ in log["val"]], validation_total=total,
                    selected_epoch=log["best"][0] if log["best"] else None,
                    selected_validation_correct=log["best"][1] if log["best"] else None,
                    test_correct=log["test"][0] if log["test"] else None,
                    test_total=log["test"][1] if log["test"] else None,
                    train_losses=log["train"])
    for name, f in (("run", "run_time.txt"), ("compile", "compile_time.txt")):
        p = run_dir / f
        measured[name] = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", p.read_text())} if p.exists() else None
    rss = run_dir / "rss_kb.txt"
    measured["peak_rss_mib_per_party"] = sorted(round(int(x) / 1024, 1) for x in rss.read_text().split()) if rss.exists() else None
    measured["truncation_domain_warning"] = "too small for low-round truncation" in log["text"]
    hard_fail = [c for c in checks if c["kind"] == "hard" and c["status"] == "FAIL"]
    band_fail = [c for c in checks if c["kind"] == "band" and c["status"] == "FAIL"]
    summary = dict(hard=f"{sum(c['status'] == 'PASS' for c in checks if c['kind'] == 'hard')}/"
                        f"{sum(c['kind'] == 'hard' for c in checks)}",
                   bands=(f"{sum(c['status'] == 'PASS' for c in checks if c['kind'] == 'band')}/"
                          f"{sum(c['kind'] == 'band' for c in checks)}") if bands else "not assessed",
                   ok=not hard_fail and not band_fail)
    return summary, checks, measured


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--bands", type=Path)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    bands = json.loads(a.bands.read_text()) if a.bands else None
    summary, checks, measured = verify(a.run_dir, bands)
    for c in checks:
        if c["status"] != "PASS":
            print("FAIL", c["kind"], c["name"], c["detail"])
    print(json.dumps(summary), "| time", measured["mp_spdz_time_seconds"], "| p0 MB", measured["party0_mb"],
          "| rounds", measured["party0_rounds"], "| global MB", measured["global_mb"])
    if a.write:
        for name, obj in (("verification.json", dict(summary=summary, checks=checks,
                                                     bands_file=str(a.bands) if a.bands else None)),
                          ("measured.json", measured)):
            p = a.run_dir / name
            if p.exists():
                sys.exit(f"refusing to overwrite {p}")
            p.write_text(json.dumps(obj, indent=1) + "\n")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
