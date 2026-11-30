"""Build the Secure BP vs Secure FF (and Plain BP / Plain FF) comparison table from MEASURED artefacts.

Run only AFTER a Secure FF run has been verified by scripts/verify/verify_secure_ff_matched.py:
  python3 scripts/build_secure_ff_comparison_table.py --measured RUN/secure_ff_measured.json --out RUN/comparison_table.md

Every number comes from a file and is cited in the table's provenance section; nothing is hardcoded:
  Secure FF  : RUN/secure_ff_measured.json (verifier output built from the run's own logs)
  Secure BP  : the saved full-run log (default ~/secure-bp-runs/.../full.log: Time, party-0 data, global data,
               rounds, `/usr/bin/time -v` max RSS and elapsed time, validation/test lines); if that log is not
               available, the repository report docs/experimental-results/secure-bp-full-run/SECURE_BP_FULL_RUN_REPORT.md
               (the two are cross-checked when both exist)
  Plain BP / Secure BP accuracies : docs/experimental-results/secure-bp-full-run/results.csv
  Plain FF   : results/baselines/ff.csv (`baseline_seed_summary`, seed 42, repetition 1)

Validation accuracy of Secure FF is the accuracy of the SELECTED checkpoint (`FFM.best`, verified against the
strict-improvement rule); the last-epoch value is a separate informational row.  The table qualifies every
scope difference: single runs, no significance claim, different learning rules and budgets (NOT equal work).
"""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BP_LOG_DEFAULT = (Path.home() / "secure-bp-runs" / "SECURE-BP-MATCHED-MATRIX-v1_full_seed42_run_20261115_234946"
                  / "full.log")
BP_REPORT = ROOT / "docs/experimental-results/secure-bp-full-run/SECURE_BP_FULL_RUN_REPORT.md"
BP_RESULTS = ROOT / "docs/experimental-results/secure-bp-full-run/results.csv"
FF_BASELINE = ROOT / "results/baselines/ff.csv"
FLOW = {True: "yes", False: "no", None: "unknown (log not available)"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_bp_log(text):
    """Secure BP run metrics from the saved full-run log (MP-SPDZ lines + `/usr/bin/time -v` block)."""
    def grab(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None
    elapsed = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (?:(\d+):)?(\d+):([\d.]+)", text)
    wall = None
    if elapsed:
        wall = int(elapsed.group(1) or 0) * 3600 + int(elapsed.group(2)) * 60 + float(elapsed.group(3))
    rss_kb = grab(r"Maximum resident set size \(kbytes\): (\d+)", int)
    time_match = re.search(r"^Time = ([\d.]+) seconds", text, re.M)
    return {"time_s": float(time_match.group(1)) if time_match else None,
            "party0_mb": grab(r"Data sent = ([\d.]+) MB in"), "party0_rounds": grab(r"Data sent = [\d.]+ MB in ~(\d+) rounds", int),
            "global_mb": grab(r"Global data sent = ([\d.]+) MB"), "max_rss_kb": rss_kb, "wall_s": wall,
            "validation": grab(r"validation loss=[\d.]+ correct=(\d+)", int),
            "test": grab(r"test loss=[\d.]+ correct=(\d+)", int),
            "uses_flow_optimization": bool(re.search(r"compile-run\.py -l ", text)),
            "truncation_domain_warning": "too small for low-round truncation" in text}


def parse_bp_report(text):
    """Fallback: the same numbers as quoted in SECURE_BP_FULL_RUN_REPORT.md (commas removed)."""
    t = text.replace(",", "")
    def grab(pattern, cast=float):
        m = re.search(pattern, t)
        return cast(m.group(1)) if m else None
    wall = re.search(r"(\d+):(\d+\.\d+) elapsed", t)
    return {"time_s": grab(r"Time = ([\d.]+) seconds"), "party0_mb": grab(r"([\d.]+) MB sent by party 0"),
            "party0_rounds": grab(r"approximately (\d+) rounds", int), "global_mb": grab(r"([\d.]+) MB (?:as )?global"),
            "max_rss_kb": grab(r"set size was (\d+) KB", int),
            "wall_s": int(wall.group(1)) * 60 + float(wall.group(2)) if wall else None,
            "validation": grab(r"validation accuracy [\d.]+% \((\d+)/"), "test": grab(r"test accuracy [\d.]+% \((\d+)/"),
            "uses_flow_optimization": None,
            "truncation_domain_warning": "low-round truncation" in text}


def load_bp(bp_log, bp_report):
    sources, log_vals, rep_vals = [], None, None
    if bp_log and Path(bp_log).exists():
        log_vals = parse_bp_log(Path(bp_log).read_text(errors="replace"))
        sources.append(f"saved run log {bp_log}")
    if Path(bp_report).exists():
        rep_vals = parse_bp_report(Path(bp_report).read_text())
        sources.append(f"report {Path(bp_report).relative_to(ROOT)}")
    vals = log_vals or rep_vals
    if not vals or vals.get("time_s") is None:
        raise SystemExit("Secure BP measurements not found (neither the saved log nor the report is parseable)")
    consistency = None
    if log_vals and rep_vals:
        keys = ("time_s", "party0_mb", "global_mb", "max_rss_kb")
        consistency = {k: (log_vals[k], rep_vals[k]) for k in keys}
        bad = {k: v for k, v in consistency.items() if v[0] != v[1]}
        if bad:
            raise SystemExit(f"Secure BP log and report disagree: {bad}")
    return vals, sources, consistency


def fmt(v, digits=None):
    if v is None:
        return "not recorded"
    if isinstance(v, float) and digits is not None:
        return f"{v:.{digits}f}"
    return f"{v:g}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v)


def checked_selected_checkpoint(m):
    """Return (selected, last) dicts; refuse measured files that lack/contradict the selected checkpoint."""
    sel, last = m.get("selected_checkpoint"), m.get("last_epoch_validation")
    if not sel or not last:
        raise SystemExit("secure_ff_measured.json has no `selected_checkpoint`/`last_epoch_validation`: "
                         "regenerate it with the corrected scripts/verify/verify_secure_ff_matched.py")
    per_epoch = m.get("validation_accuracy_pct") or []
    total = sel["validation_total"]
    counts = [round(e["accuracy"] * total / 100.0) for e in per_epoch]
    best_epoch, best = 0, -1
    for i, c in enumerate(counts, 1):                         # strict improvement: earliest maximal epoch
        if c > best:
            best, best_epoch = c, i
    if (sel["epoch"], sel["validation_correct"]) != (best_epoch, best) or last["epoch"] != len(counts) \
            or last["validation_correct"] != counts[-1]:
        raise SystemExit("selected_checkpoint / last_epoch_validation contradict the per-epoch validation counts")
    return sel, last


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bp-log", type=Path, default=BP_LOG_DEFAULT)
    ap.add_argument("--bp-report", type=Path, default=BP_REPORT)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    m = json.loads(args.measured.read_text())
    sel, last = checked_selected_checkpoint(m)
    bp, bp_sources, consistency = load_bp(args.bp_log, args.bp_report)
    results = read_csv(BP_RESULTS)
    sbp = {(r["split"], r["epoch"]): r for r in results if r["method"] == "Secure BP"}
    pbp = {(r["split"], r["epoch"]): r for r in results if r["method"] == "Plain BP"}
    ff = [r for r in read_csv(FF_BASELINE)
          if r["record_type"] == "baseline_seed_summary" and r["seed"] == "42" and r["repetition"] == "1"][0]
    rss = m.get("party_peak_rss_mb") or []
    compile_rss_mb = (float(m["compile"]["compile_peak_rss_kb"]) / 1024) if m.get("compile") else None
    ff_wall = float(m["run_wall_seconds"]["run_wall_seconds"]) if m.get("run_wall_seconds") else None
    ff_compile = float(m["compile"]["compile_wall_seconds"]) if m.get("compile") else None
    bp_rss_mb = bp["max_rss_kb"] / 1024 if bp.get("max_rss_kb") else None
    bp_val = float(sbp[("validation", "5")]["accuracy_pct"])

    L = [
        "# Secure BP vs Secure FF (seed 42) -- measured values only",
        "",
        "**Single run per method, one seed. No variance estimate and no statistical-significance claim.** "
        "Secure BP and Secure FF use different learning rules, budgets and workloads by design "
        "(see docs/reports/secure_ff_comparison_plan.md): this is **not** an equal-work comparison and the rows "
        "must not be read as a speed or efficiency ranking.",
        "",
        "| Quantity | Secure BP (SECURE-BP-MATCHED-v1) | Secure FF (SECURE-FF-MATCHED-v1) |",
        "|---|---:|---:|",
        f"| MP-SPDZ `Time` (s; the log states: including preprocessing) | {fmt(bp['time_s'])} | {fmt(m.get('mp_spdz_time_seconds'))} |",
        f"| External wall-clock (s) -- scopes differ, see note 1 | {fmt(bp['wall_s'], 2)} | {fmt(ff_wall)} |",
        f"| Compile time (s) | not recorded separately | {fmt(ff_compile)} |",
        f"| Party-0 data sent (MB) | {fmt(bp['party0_mb'])} | {fmt(m.get('party0_data_sent_mb'))} |",
        f"| Global data sent (MB, all parties; not party-0 x 3) | {fmt(bp['global_mb'])} | {fmt(m.get('global_data_sent_mb'))} |",
        f"| Party-0 runtime rounds (measured, `~` as printed by MP-SPDZ) | {fmt(bp['party0_rounds'])} | {fmt(m.get('party0_runtime_rounds'))} |",
        f"| Peak RSS (MB) -- scopes differ, see note 2 | {fmt(bp_rss_mb, 1)} (whole compile-run command) | "
        f"{fmt(max(rss) if rss else None)} (max of per-party peaks {', '.join(str(x) for x in rss)}) |",
        f"| Selected checkpoint | final epoch 5 (no checkpoint selection) | layer-2 epoch {sel['epoch']} |",
        f"| **Selected checkpoint validation accuracy (%)** | {sbp[('validation', '5')]['accuracy_pct']} "
        f"({bp['validation']}/1000, final-epoch model) | {sel['validation_accuracy_pct']:.1f} "
        f"({sel['validation_correct']}/{sel['validation_total']}, `FFM.best`) |",
        f"| Last-epoch validation accuracy (%) (informational only) | {sbp[('validation', '5')]['accuracy_pct']} (epoch 5) | "
        f"{last['validation_accuracy_pct']:.1f} (layer-2 epoch {last['epoch']}) |",
        f"| Test accuracy (%) (selected checkpoint for FF) | {sbp[('test', '5')]['accuracy_pct']} ({bp['test']}/1000) | "
        f"{fmt(m.get('test_accuracy_pct'))} |",
        f"| Plain counterpart, seed 42, validation (%) | {pbp[('validation', '5')]['accuracy_pct']} (Plain BP, epoch 5) | "
        f"{ff['best_validation_accuracy_pct']} (Plain FF, selected epoch {ff['selected_layer2_epoch']}) |",
        f"| Plain counterpart, seed 42, test (%) | {pbp[('test', '5')]['accuracy_pct']} (Plain BP) | "
        f"{ff['final_test_all_layers_pct']} (Plain FF, Benchmark v1) |",
        "",
        "## Secure FF phases (party-0 timer deltas; MB and rounds are party-0 counters)",
        "",
        "| Phase | Calls | Total seconds | Total MB | Total rounds |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, totals in m.get("phase_totals", {}).items():
        L.append(f"| {name} | {len(m['phases'][name])} | {totals['seconds']:.3f} | {totals['mb']:.2f} | "
                 f"{totals['rounds']:,} |")
    L += [
        "",
        "Phase deltas come from the cumulative `Stopped timer` lines of party 0; they exclude input reading and "
        "model loading, whereas `Time` covers everything the party executed. Do not subtract phases from `Time` "
        "or compare them across rows. Compiler-estimated rounds are not runtime rounds and are not shown.",
        "",
        "## Notes on scopes",
        "",
        "1. **Wall-clock.** Secure BP: `/usr/bin/time` around the whole `compile-run.py` command (compilation + "
        "three party processes). Secure FF: `/usr/bin/time` around `Scripts/ring.sh` only; its compile time is the "
        "separate row.",
        "2. **Peak RSS.** Secure BP: *Maximum resident set size* of the whole `compile-run.py` command tree "
        "(compile and party processes are not separable; it may reflect the compile step - the Secure FF "
        f"compile step alone peaked at {fmt(compile_rss_mb, 1)} MB). Secure FF: peak RSS of each of the three "
        "party processes measured by a per-process wrapper, compile excluded. The two values are not like-for-like.",
        "3. **Compile flags.** The Secure BP run was compiled through `compile-run.py -l -M -E ring` "
        f"(`-l` recorded in its log: {FLOW.get(bp.get('uses_flow_optimization'))}); the Secure FF run through "
        "`compile.py -M -E ring` without `-l`. `-l` rewrites `for ... in range` and `if` statements of the "
        "source text; it has not been used or evaluated for `ff_matched.mpc`, `bp_matched_matrix.mpc` contains "
        "no `if` statements, and the effect of `-l` on its `for` loops has not been isolated.",
        "4. **Truncation-domain warning.** MP-SPDZ printed \"The computation domain is too small for low-round "
        f"truncation ...\" in the Secure BP log ({bp.get('truncation_domain_warning')}) and in the Secure FF log "
        f"({bool(m.get('log_warnings'))}); both runs completed with exit status 0 and the warning is an unresolved "
        "limitation of the common 64-bit-ring configuration, not an error.",
        "5. **Preprocessing.** Both `Time` lines are labelled by MP-SPDZ as including preprocessing (offline phase).",
        "6. **Accuracy rows.** Secure FF validation accuracy is that of the *selected* checkpoint; the last-epoch "
        "value is shown separately and is not the selected checkpoint. Secure BP reports its final-epoch model.",
        "",
        "## Provenance",
        "",
        f"* Secure FF: `{args.measured}`",
        f"* Secure BP metrics: {'; '.join(bp_sources)}"
        + (f" (log and report agree on Time, party-0 data, global data and RSS: {consistency})" if consistency else ""),
        f"* Accuracies: `{BP_RESULTS.relative_to(ROOT)}`; Plain FF: `{FF_BASELINE.relative_to(ROOT)}`",
    ]
    args.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
