"""Verify SECURE-FF-PRESCALE-v1 MPC logs against the independent Python references.

Each MPC mode produces `name=value` lines; this script parses the party-0 stdout
logs of one run directory (runs/<mode>/run_stdout.log) and compares them with
scripts/reference/ff_prescale_reference.py (float / PyTorch-compatible reference;
emulator values are informational).  Tolerances are in TOLERANCE_ULPS and were
calibrated from 10 independent real MPC runs per mode (calibration/ in the
evidence tree), rule max(4, ceil(2 x worst observed)) ulp unless stated.

Usage: verify_ff_prescale.py --run-dir RUN [--model M --images I] [--json-out F] [--report-only]
"""
import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_prescale_reference as R  # noqa: E402

ULP = R.ULP
LINE = re.compile(r"^([A-Za-z0-9_.]+)=(.*)$")
PREFIXES = ("N", "M", "G", "F", "I", "AGG")

# Absolute tolerances in ulps (1 ulp = 2^-16).  Rule: max(4, ceil(2 x worst error observed over
# 10 independent real MPC runs of the whole experiment set per test class)).  Worst observed
# (ulp): P01 1.50, P02 3.23, P03 2.27, P04 (Newton) 1.23, P05 8.92, P06 6.00, P07 18.64.
# P07 includes the quantisation of the trained weights/pixels to 2^-16 (the float reference uses
# the unquantised model), which is why it is larger than the single-operation tests.
# Calibration data: results/mpc/ff/pre_scaling/SECURE-FF-PRESCALE-v1/calibration/.
# Statistical tests (P10) use chi-square p=0.001 critical values instead of ulps.
TOLERANCE_ULPS = {
    "P01": 4, "P02": 7, "P03": 5, "P04": 4, "P05": 18, "P06": 12, "P07": 38,
}


def tol(test_id):
    key = test_id.split(":")[0]
    return TOLERANCE_ULPS.get(key, 0) * ULP


def parse_log(path):
    values, warnings = {}, []
    for raw in Path(path).read_text(errors="replace").splitlines():
        m = LINE.match(raw.strip())
        if m and m.group(1).split(".")[0] in PREFIXES:
            text = m.group(2).replace("NaN", "None").replace("inf", "None")
            values[m.group(1)] = ast.literal_eval(text)
        elif re.search(r"\berror\b|exception|abort|fail", raw, re.I) and "Time" not in raw:
            warnings.append(raw.strip())
    return values, warnings


def flat(v):
    if isinstance(v, (list, tuple)):
        for i in v:
            yield from flat(i)
    else:
        yield float("nan") if v is None else float(v)


def maxabs(a, b):
    fa, fb = list(flat(a)), list(flat(b))
    if len(fa) != len(fb) or any(math.isnan(x) for x in fa):
        return None
    return max((abs(x - y) for x, y in zip(fa, fb)), default=0.0)


class Report:
    def __init__(self):
        self.rows = []

    def add(self, test_id, description, fixture, expected, actual, evidence, error=None,
            passed=None, tolerance=None, extra=None, statistic=False):
        t = tol(test_id) if tolerance is None else tolerance
        if error is None and actual is not None:
            error = maxabs(actual, expected)
        if passed is None:
            passed = error is not None and error <= t
        row = {"test_id": test_id, "description": description, "fixture": fixture,
               "expected": expected, "actual": actual, "max_abs_error": error,
               "max_ulp_error": None if (error is None or statistic) else error / ULP,
               "statistic": statistic,
               "tolerance": t, "evidence": str(evidence), "passed": bool(passed)}
        if extra:
            row.update(extra)
        self.rows.append(row)
        return row


# ---------------------------------------------------------------------------
def verify_norm(rep, run):
    v, _ = parse_log(run / "run_stdout.log")
    for i, (name, row) in enumerate(R.NORM_CASES):
        ref_t, ref_m = R.torch_normalize(row), R.math_normalize(row)
        a1, a0 = v.get(f"N.v1.{i}"), v.get(f"N.v0.{i}")
        rep.add(f"P01:v1:{name}", "stable max-scaled L2 normalisation vs PyTorch-compatible reference",
                name, ref_t, a1, run / "run_stdout.log",
                extra={"math_ref_diff_ulp": (maxabs(ref_t, ref_m) or 0) / ULP,
                       "emulator_diff_ulp": None if a1 is None else maxabs(a1, R.emulate_v1(row)) / ULP})
    # Characterisation of the OLD scheme (Tiny v1 normalisation): documented defect.
    zero_cases = ("single_min_2^-16", "single_2^-9", "single_2^-10")
    names = [n for n, _ in R.NORM_CASES]
    for name in names:
        i = names.index(name)
        row = R.NORM_CASES[i][1]
        a0 = v.get(f"N.v0.{i}")
        err = maxabs(a0, R.torch_normalize(row)) if a0 is not None else None
        if name in zero_cases:
            # g = h.h is below one ulp: probabilistic truncation returns 0 with probability
            # 1 - g/ulp (75 % for 2^-9, 94 % for 2^-10, ~100 % for 2^-16) and otherwise 1 ulp,
            # i.e. a wrong scale.  Either way the output is not the unit vector (error >= 0.25).
            rep.add(f"P01:v0_defect:{name}",
                    "OLD scheme returns the zero vector or a mis-scaled vector instead of the unit vector",
                    name, "|error| >= 0.25 (documented defect)", a0, run / "run_stdout.log", error=err,
                    passed=err is not None and err >= 0.25, tolerance=0.0,
                    extra={"old_scheme_error_ulp": None if err is None else err / ULP,
                           "old_scheme_all_zero": a0 is not None and all(x == 0 for x in flat(a0))})
        else:
            rep.add(f"P01:v0_obs:{name}", "OLD scheme (observation, not a pass/fail target)",
                    name, "n/a", None, run / "run_stdout.log", error=err, passed=True,
                    tolerance=0.0, extra={"old_scheme_error_ulp": None if err is None else (
                        float("nan") if math.isnan(err) else err / ULP)})


def verify_math(rep, run):
    v, _ = parse_log(run / "run_stdout.log")
    ev = run / "run_stdout.log"
    grid = R.SOFTPLUS_GRID
    inside = [i for i, u in enumerate(grid) if abs(u) <= 8]
    for key, fn, tid in (("M.softplus", R.softplus, "P02"), ("M.sigmoid", R.sigmoid, "P03")):
        act = v.get(key)
        exp = [fn(u) for u in grid]
        if act is None:
            rep.add(f"{tid}:{key}", key, grid, exp, None, ev)
            continue
        rep.add(f"{tid}:{key}:|u|<=8", f"{key} over the audit range (measured u in +-7.2)",
                [grid[i] for i in inside], [exp[i] for i in inside], [act[i] for i in inside], ev)
        far = [i for i in range(len(grid)) if i not in inside]
        rep.add(f"{tid}x:{key}:|u|>8", f"{key} beyond the audit range (characterisation)",
                [grid[i] for i in far], [exp[i] for i in far], [act[i] for i in far], ev,
                passed=True, tolerance=0.0)
    s = R.RSQRT_GRID
    exp = [1 / math.sqrt(x) for x in s]
    for key, label in (("M.rs_y0", "sqrt+division"), ("M.rs_newton", "sqrt+division+1 Newton"),
                       ("M.rs_invertsqrt", "InvertSqrt (Lu et al.)")):
        act = v.get(key)
        if act is None:
            continue
        # operating range of the stable normalisation: s in [1, 128]  (s = u.u, max|u| ~ 1)
        idx = [i for i, x in enumerate(s) if 1.0 <= x <= 128.0]
        rel = max(abs(act[i] - exp[i]) / exp[i] for i in idx)
        rep.add(f"P04:{key}:s in [1,128]", f"1/sqrt(s), {label}, operating range of V1 normalisation",
                [s[i] for i in idx], [exp[i] for i in idx], [act[i] for i in idx], ev,
                passed=True if key != "M.rs_newton" else None,
                extra={"max_rel_error": rel, "max_ulp_error_abs": maxabs([act[i] for i in idx], [exp[i] for i in idx]) / ULP})
        allrel = [(s[i], abs(act[i] - exp[i]) / exp[i]) for i in range(len(s)) if act[i] is not None]
        rep.add(f"P04x:{key}:full grid", f"1/sqrt(s), {label}, characterisation over the whole grid",
                s, exp, act, ev, passed=True, tolerance=0.0,
                extra={"rel_error_by_s": allrel})
    am_exp = [R.argmax_first(r) for r in R.ARGMAX_ROWS]
    rep.add("P08:argmax", "secure argmax, lowest index wins ties (incl. 1-ulp leads)",
            R.ARGMAX_ROWS, am_exp, v.get("M.am_out"), ev, tolerance=0.0)


def verify_negative(rep, run, kind):
    v, _ = parse_log(run / "run_stdout.log")
    ev = run / "run_stdout.log"
    if kind == "mapping":
        y, r, neg = v.get("G.y"), v.get("G.r"), v.get("G.neg")
        exp = [R.negative_label(a, b) for a, b in zip(R.MAPPING_Y, R.MAPPING_R)]
        rep.add("P09:mapping", "(y + r) mod 10 for all 10 labels x 9 offsets (public synthetic)",
                "y=0..9, r=1..9", exp, neg, ev, tolerance=0.0)
        rep.add("P09:mapping_inputs_echo", "inputs echoed correctly", "y, r",
                [R.MAPPING_Y, R.MAPPING_R], [y, r], ev, tolerance=0.0)
        if neg:
            rep.add("P09:never_equal_true", "negative != true label for all 90 pairs", "all pairs",
                    0, sum(a == b for a, b in zip(y, neg)), ev, passed=all(a != b for a, b in zip(y, neg)),
                    error=0.0)
            rep.add("P09:in_range", "negative in 0..9 for all 90 pairs", "all pairs", "0..9", [min(neg), max(neg)],
                    ev, passed=min(neg) >= 0 and max(neg) <= 9, error=0.0)
        return
    n = R.N_RANDOM
    agg_ok = all(k in v for k in ("AGG.violations", "AGG.in_range", "AGG.failures"))
    rep.add("P10:violations", "secure negatives equal to the true label (secret count)", f"N={n}",
            0, v.get("AGG.violations"), ev, passed=v.get("AGG.violations") == 0, error=0.0)
    rep.add("P10:in_range", "secure negatives inside 0..9 (secret count)", f"N={n}", n,
            v.get("AGG.in_range"), ev, passed=v.get("AGG.in_range") == n, error=0.0)
    rep.add("P10:rejection_failures", "rejection-sampling failures (probability 8.7e-19 per label)",
            f"N={n}", 0, v.get("AGG.failures"), ev, passed=v.get("AGG.failures") == 0, error=0.0)
    if kind == "diag":
        y, neg, off = v["G.y"], v["G.neg"], v["G.offsets"]
        rep.add("P10:reference_mapping", "revealed (y, offset) -> negative agrees with Python mapping",
                f"N={n}", [R.negative_label(a, b) for a, b in zip(y, off)], neg, ev, tolerance=0.0)
        rep.add("P10:offset_range", "offsets in 1..9", f"N={n}", "1..9", [min(off), max(off)], ev,
                passed=min(off) >= 1 and max(off) <= 9, error=0.0)
        counts = [off.count(k) for k in range(1, 10)]
        chi = R.chi_square_uniform(counts)
        rep.add("P10:offset_uniform", "chi-square(8 dof) of offset counts vs uniform, p=0.001 critical 26.12",
                f"N={n}", "uniform", counts, ev, error=chi, passed=chi < R.CHI2_CRIT_P001[8],
                tolerance=R.CHI2_CRIT_P001[8], extra={"chi_square": chi, "counts": counts}, statistic=True)
        table = [[sum(1 for a, b in zip(y, off) if a == lab and b == k) for k in range(1, 10)]
                 for lab in range(10)]
        expected = n / 90
        chi2 = sum((c - expected) ** 2 / expected for row in table for c in row)
        rep.add("P10:label_offset_independence",
                "chi-square(80 dof) of the 10x9 (label, offset) table, p=0.001 critical 120.10",
                f"N={n}", "uniform", table, ev, error=chi2, passed=chi2 < R.CHI2_CRIT_P001[80],
                tolerance=R.CHI2_CRIT_P001[80], extra={"chi_square": chi2}, statistic=True)
        hist = v.get("G.hist")
        rep.add("P10:secret_hist_matches_revealed", "secret in-MPC histogram equals recount of revealed offsets",
                f"N={n}", counts, hist, ev, tolerance=0.0)
        neg_counts = [neg.count(c) for c in range(10)]
        rep.add("P10:negative_label_marginal", "negative labels roughly uniform over 0..9 "
                "(true labels are uniform by construction)", f"N={n}", "uniform", neg_counts, ev,
                error=R.chi_square_uniform(neg_counts),
                passed=R.chi_square_uniform(neg_counts) < 27.88, tolerance=27.88,
                statistic=True)  # 9 dof, p=0.001
    else:  # prod: only aggregates were opened
        extra = [k for k in v if not k.startswith("AGG.")]
        rep.add("P10:prod_disclosure", "prod mode opens only AGG.violations / in_range / failures",
                f"N={n}", ["AGG.failures", "AGG.in_range", "AGG.violations"], sorted(v), ev,
                passed=not extra and agg_ok, error=0.0)


def verify_forward(rep, run, model, images):
    v, _ = parse_log(run / "run_stdout.log")
    ev = run / "run_stdout.log"
    model = json.loads(Path(model).read_text())
    images = json.loads(Path(images).read_text())
    rows = [R.add_label(images["images"][k], images["labels"][k]) for k in range(2)]
    rows += [R.add_label(images["images"][k], R.negative_label(images["labels"][k], r))
             for k, r in enumerate((3, 7))]
    gf, nf = R.forward_layers(rows, R.float_params(model), "float")
    gq, nq = R.forward_layers([[R.q(x) for x in r] for r in rows], R.quantize_params(model), "fixed")
    rep.add("P05:g1", "layer-1 goodness (pre-normalisation), 2 pos + 2 neg rows", "784-128-128 fixture",
            gf[0], v.get("F.g1"), ev, extra={"emulator_diff_ulp": (maxabs(v.get("F.g1"), gq[0]) or 0) / ULP})
    rep.add("P05:g2", "layer-2 goodness on normalised layer-1 output", "784-128-128 fixture",
            gf[1], v.get("F.g2"), ev, extra={"emulator_diff_ulp": (maxabs(v.get("F.g2"), gq[1]) or 0) / ULP})
    rep.add("P06:norm2", "layer-2 normalised activations (4 x 128)", "784-128-128 fixture",
            nf[1], v.get("F.norm2"), ev, extra={"emulator_diff_ulp": (maxabs(v.get("F.norm2"), nq[1]) or 0) / ULP})
    rep.add("P06:norm1_first16", "layer-1 normalised activations, row 0, first 16 components",
            "784-128-128 fixture", nf[0][0][:16], v.get("F.norm1_row0_first16"), ev)
    rep.add("P06:norm1_unit", "||normalised layer-1 row||^2 == 1", "784-128-128 fixture",
            [1.0] * 4, v.get("F.norm1_sumsq"), ev)


def verify_infer(rep, run, model, images, k):
    v, _ = parse_log(run / "run_stdout.log")
    ev = run / "run_stdout.log"
    model = json.loads(Path(model).read_text())
    images = json.loads(Path(images).read_text())
    pf, pq = R.float_params(model), R.quantize_params(model)
    preds = v.get("I.pred", v.get("AGG.pred"))
    exp_pred, exp_scores = [], []
    for i in range(k):
        img = images["images"][i]
        sf = R.candidate_scores(img, pf, "float")
        exp_scores.append(sf)
        exp_pred.append(R.argmax_first(sf))
        if f"I.score.{i}" in v:
            sq = R.candidate_scores([R.q(x) for x in img], pq, "fixed")
            ordered = sorted(sf, reverse=True)
            rep.add(f"P07:scores:{i}", f"10 candidate scores sum_l g_l, image {i}", f"MNIST test idx {images['indices'][i]}",
                    sf, v[f"I.score.{i}"], ev,
                    extra={"emulator_diff_ulp": (maxabs(v[f"I.score.{i}"], sq) or 0) / ULP,
                           "float_top2_gap": ordered[0] - ordered[1]})
    gaps = [sorted(s, reverse=True)[0] - sorted(s, reverse=True)[1] for s in exp_scores]
    ok = preds == exp_pred
    # Disagreement is only acceptable when the float top-2 gap is below the measured score error.
    err = max((r["max_abs_error"] for r in rep.rows if r["test_id"].startswith("P07:scores")),
              default=0.0)
    explained = all(p == e or g < 2 * err for p, e, g in zip(preds or [], exp_pred, gaps))
    rep.add("P07:prediction", "predicted label = argmax_c sum_l g_l(x, c) (all-layer candidate inference)",
            f"{k} MNIST test images", exp_pred, preds, ev, error=0.0 if ok else None,
            passed=preds is not None and (ok or explained), tolerance=0.0,
            extra={"true_labels": images["labels"][:k], "float_top2_gaps": gaps})


def verify_all(args):
    rep = Report()
    for kind, fn in (("norm", verify_norm), ("math", verify_math)):
        d = args.run_dir / kind
        if d.exists():
            fn(rep, d)
    for sub, kind in (("negative_mapping", "mapping"), ("negative_diag", "diag"), ("negative_prod", "prod")):
        d = args.run_dir / sub
        if d.exists():
            verify_negative(rep, d, kind)
    if (args.run_dir / "forward").exists():
        verify_forward(rep, args.run_dir / "forward", args.model, args.images)
    if (args.run_dir / "infer").exists():
        verify_infer(rep, args.run_dir / "infer", args.model, args.images, args.k)
    if (args.run_dir / "infer_prod").exists() and (args.run_dir / "infer").exists():
        vp, _ = parse_log(args.run_dir / "infer_prod" / "run_stdout.log")
        vd, _ = parse_log(args.run_dir / "infer" / "run_stdout.log")
        ev = args.run_dir / "infer_prod" / "run_stdout.log"
        rep.add("P07:prod_prediction_matches_diag", "prod mode predictions equal diag-mode predictions",
                f"{args.k} images", vd.get("I.pred"), vp.get("AGG.pred"), ev, tolerance=0.0)
        rep.add("P07:prod_disclosure", "prod inference opens only AGG.pred (predicted labels)",
                f"{args.k} images", ["AGG.pred"], sorted(vp), ev, passed=sorted(vp) == ["AGG.pred"],
                error=0.0)
    return rep


def render(rep):
    lines = [f"{'test':<56}{'max_abs/stat':>13}{'ulp':>10}{'tol(ulp|stat)':>14}  result"]
    for r in rep.rows:
        f = lambda x, fmt: "-" if x is None else fmt % x  # noqa: E731
        lines.append(f"{r['test_id'][:55]:<56}{f(r['max_abs_error'], '%.2e'):>13}"
                     f"{f(r['max_ulp_error'], '%.2f'):>10}"
                     f"{(r['tolerance'] if r.get('statistic') else r['tolerance'] / ULP):>14.1f}  "
                     f"{'PASS' if r['passed'] else 'FAIL'}")
    failed = [r["test_id"] for r in rep.rows if not r["passed"]]
    lines.append(f"tests={len(rep.rows)} failed={len(failed)}")
    return "\n".join(lines), failed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--json-out", type=Path)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    rep = verify_all(args)
    text, failed = render(rep)
    print(text)
    if args.json_out:
        args.json_out.write_text(json.dumps(rep.rows, indent=1, default=str) + "\n")
    if failed and not args.report_only:
        sys.exit(1)


if __name__ == "__main__":
    main()
