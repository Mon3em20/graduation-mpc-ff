"""Verify Secure FF Tiny MPC logs against the independent Python reference.

Inputs are the revealed diagnostics of `ff_tiny components` and
`ff_tiny train diag` (and optionally `ff_tiny train prod`).  Expected values
come from scripts/reference/ff_tiny_reference.py (IEEE double precision); the
sfix(16,31) quantization emulator is reported as extra, informational context.

Absolute tolerances are in TOLERANCE_ULPS.  They were calibrated from measured
errors of repeated real MPC runs (see docs/reports/secure_ff_tiny.md, section
"Tolerance calibration"), not chosen to make a test pass.  1 ulp = 2**-16.

Usage:
    verify_ff_tiny.py --train-log L --components-log C [--prod-log P]
                      [--json-out report.json] [--report-only]
Exit status 1 when any test fails (unless --report-only).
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
import ff_tiny_reference as REF  # noqa: E402

ULP = REF.ULP
B = REF.FIXTURE["batch_size"]

# Absolute tolerances in ulps of sfix(16,31) (1 ulp = 2**-16 = 1.526e-5).
# Rule: tolerance = max(4, ceil(2 x worst error over 10 independent real MPC
# runs, per test class)) ulp; exact (0) for the integer-valued ReLU outputs
# and the all-zero normalisation row.  Calibration data:
# results/mpc/ff/tiny/SECURE-FF-TINY-v1/calibration/ (calibration_summary.json).
# Worst observed (ulp): T02 8.14, T03 4.54, T04 2.95, T05 7.96, T06 4.06,
# T07 3.51, T08 5.04, T09 1.22, T10 1.53, T11(train) 2.03, T11 norm grid 12.80
# (dominated by the g=400 row: 1/sqrt(g) = 0.05 has only ~2^-17 absolute
# resolution), T12 3.32, T13 3.51, T14 1.53, T16 12.25, T17 4.95.
TOLERANCE_ULPS = {
    "T01": 0, "T02": 17, "T03": 10, "T04": 6, "T05": 16, "T06": 9, "T07": 8,
    "T08": 11, "T09": 4, "T10": 4, "T11": 5, "T11:l2_norm_rows": 26,
    "T11:l2_zero_row": 0, "T12": 7, "T13": 8, "T14": 4, "T16": 25, "T17": 10,
}


def tolerance_for(test_id):
    key = test_id if test_id in TOLERANCE_ULPS else test_id.split(":")[0]
    return TOLERANCE_ULPS[key] * ULP


LINE = re.compile(r"^([A-Za-z0-9_.]+)=(.*)$")


def parse_log(path):
    """Return {name: python value} for every `name=value` diagnostic line and
    the list of non-diagnostic lines that look like errors/warnings."""
    values, warnings = {}, []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = LINE.match(raw.strip())
        if match and match.group(1).split(".")[0] in (
                "C", "L1U1", "L1U2", "L2U1", "L2U2", "L1", "L2", "INF1", "INF2",
                "INF", "AGG"):
            values[match.group(1)] = ast.literal_eval(match.group(2))
        elif re.search(r"error|exception|nan|inf\b|abort|fail", raw, re.I):
            warnings.append(raw.strip())
    return values, warnings


def flat(value):
    return list(REF.flatten(value))


def errors(actual, expected):
    a, e = flat(actual), flat(expected)
    if len(a) != len(e):
        return None, None
    abs_err = max((abs(x - y) for x, y in zip(a, e)), default=0.0)
    rel = [abs(x - y) / abs(y) for x, y in zip(a, e) if abs(y) >= 1e-2]
    return abs_err, max(rel, default=0.0)


class Report:
    def __init__(self, report_only):
        self.rows = []
        self.report_only = report_only

    def check(self, test_id, description, fixture, actual, expected, evidence,
              emulator=None, tolerance=None):
        tol = tolerance_for(test_id) if tolerance is None else tolerance
        abs_err, rel_err = (None, None) if actual is None else errors(actual, expected)
        row = {
            "test_id": test_id, "description": description, "fixture": fixture,
            "expected": expected, "actual": actual,
            "max_abs_error": abs_err, "max_rel_error": rel_err,
            "tolerance": tol, "evidence": evidence,
            "passed": abs_err is not None and abs_err <= tol,
        }
        if emulator is not None and actual is not None:
            row["emulator_max_abs_diff"] = errors(actual, emulator)[0]
        self.rows.append(row)
        return row


def verify(train_log, components_log, prod_log=None, report_only=False):
    rep = Report(report_only)
    ref = REF.float_reference()
    emu = REF.fixed_reference()
    cf = REF.COMPONENT_FIXTURE
    fx = REF.FIXTURE

    # ---------------- components ----------------
    if components_log:
        c, c_warn = parse_log(components_log)
        ev = str(components_log)
        relu_expected = [v if v > 0 else 0.0 for v in cf["relu_in"]]
        rep.check("T01:relu_out", "ReLU on negative/zero/positive secret inputs",
                  {"relu_in": cf["relu_in"]}, c.get("C.relu_out"), relu_expected, ev)
        rep.check("T01:relu_mask", "strict-positive ReLU derivative (0 at z == 0)",
                  {"relu_in": cf["relu_in"]}, c.get("C.relu_mask"),
                  [1.0 if v > 0 else 0.0 for v in cf["relu_in"]], ev)
        rep.check("T03:softplus_grid", "stable softplus on secret grid [-16,16]",
                  {"softplus_in": cf["softplus_in"]}, c.get("C.softplus"),
                  [REF.softplus(v) for v in cf["softplus_in"]], ev)
        rep.check("T04:sigmoid_grid", "stable sigmoid on secret grid [-16,16]",
                  {"softplus_in": cf["softplus_in"]}, c.get("C.sigmoid"),
                  [REF.sigmoid(v) for v in cf["softplus_in"]], ev)
        rows = cf["norm_in"]
        rep.check("T02:goodness_rows", "goodness sum h^2 of six secret rows",
                  {"norm_in": rows}, c.get("C.goodness"), REF.goodness(rows), ev)
        rep.check("T11:l2_norm_rows", "L2 normalisation incl. all-zero row",
                  {"norm_in": rows}, c.get("C.norm_out"), REF.l2_normalize(rows), ev)
        rep.check("T11:l2_zero_row", "all-zero row normalises to zero (PyTorch eps)",
                  {"row": rows[0]}, (c.get("C.norm_out") or [None])[0],
                  REF.l2_normalize([rows[0]])[0], ev)
        warnings = list(c_warn)
    else:
        warnings = []

    # ---------------- train (diag) ----------------
    t, t_warn = parse_log(train_log)
    warnings += t_warn
    ev = str(train_log)
    fx_in = {"W1": fx["W1"], "b1": fx["b1"], "W2": fx["W2"], "b2": fx["b2"],
             "x_pos": fx["x_pos"], "x_neg": fx["x_neg"],
             "theta": fx["threshold"], "lr": fx["learning_rate"]}
    theta, lr = fx["threshold"], fx["learning_rate"]

    present = 0
    for l in (1, 2):
        for u in (1, 2):
            tag = f"L{l}U{u}"
            r = ref["layers"][l - 1]["updates"][u - 1]
            e = emu["layers"][l - 1]["updates"][u - 1]
            rep.check(f"T05:{tag}", f"positive branch z,h,g ({tag})", fx_in,
                      [t.get(f"{tag}.z", [None] * 4)[:B], t.get(f"{tag}.h", [None] * 4)[:B],
                       t.get(f"{tag}.g", [None] * 4)[:B]] if f"{tag}.z" in t else None,
                      [r["z"][:B], r["h"][:B], r["g"][:B]], ev,
                      [e["z"][:B], e["h"][:B], e["g"][:B]])
            rep.check(f"T06:{tag}", f"negative branch z,h,g ({tag})", fx_in,
                      [t[f"{tag}.z"][B:], t[f"{tag}.h"][B:], t[f"{tag}.g"][B:]]
                      if f"{tag}.z" in t else None,
                      [r["z"][B:], r["h"][B:], r["g"][B:]], ev,
                      [e["z"][B:], e["h"][B:], e["g"][B:]])
            rep.check(f"T02:{tag}", f"goodness before normalisation ({tag})", fx_in,
                      t.get(f"{tag}.g"), r["g"], ev, e["g"])
            rep.check(f"T03:{tag}", f"softplus terms ({tag})", fx_in,
                      t.get(f"{tag}.softplus"), r["softplus"], ev, e["softplus"])
            rep.check(f"T04:{tag}", f"sigmoid (dL/dg magnitude) ({tag})", fx_in,
                      t.get(f"{tag}.sigmoid"), r["sigmoid"], ev, e["sigmoid"])
            rep.check(f"T07:{tag}", f"local loss mean+ mean ({tag})", fx_in,
                      t.get(f"{tag}.loss"), r["loss"], ev, e["loss"])
            rep.check(f"T08:{tag}:dz", f"dL/dz analytical ({tag})", fx_in,
                      t.get(f"{tag}.dz"), r["dz"], ev, e["dz"])
            rep.check(f"T08:{tag}:dW_db", f"dW, db analytical ({tag})", fx_in,
                      [t.get(f"{tag}.dW"), t.get(f"{tag}.db")] if f"{tag}.dW" in t else None,
                      [r["dW"], r["db"]], ev, [e["dW"], e["db"]])
            # Finite-difference gradient at the reference parameters of this step.
            W_in, b_in, x_pos_in, x_neg_in = step_inputs(ref, l, u)
            fd_dW, fd_db = REF.finite_difference_gradients(
                x_pos_in, x_neg_in, W_in, b_in, theta)
            rep.check(f"T08:{tag}:fd", f"dW, db vs finite differences ({tag})",
                      {**fx_in, "fd_step": 1e-6},
                      [t.get(f"{tag}.dW"), t.get(f"{tag}.db")] if f"{tag}.dW" in t else None,
                      [fd_dW, fd_db], ev)
            rep.check(f"T09:{tag}", f"SGD weight update W - lr dW ({tag})", fx_in,
                      t.get(f"{tag}.W_new"), r["W"], ev, e["W"])
            rep.check(f"T10:{tag}", f"SGD bias update b - lr db ({tag})", fx_in,
                      t.get(f"{tag}.b_new"), r["b"], ev, e["b"])
            present += all(f"{tag}.{k}" in t for k in ("W_new", "b_new", "loss"))

    for l in (1, 2):
        lr_ref, lr_emu = ref["layers"][l - 1], emu["layers"][l - 1]
        rep.check(f"T11:L{l}", f"L2-normalised layer-{l} output after training",
                  fx_in, t.get(f"L{l}.norm"), lr_ref["norm"], ev, lr_emu["norm"])
        rep.check(f"T02:L{l}final", f"final goodness layer {l} (frozen forward)",
                  fx_in, t.get(f"L{l}.final_g"), lr_ref["final_g"], ev, lr_emu["final_g"])

    # Layer-wise training completes: all four updates present and losses match
    # and decrease within each layer (as in the reference).
    for l in (1, 2):
        losses = [t.get(f"L{l}U{u}.loss") for u in (1, 2)]
        expected = [ref["layers"][l - 1]["updates"][u]["loss"] for u in (0, 1)]
        row = rep.check(f"T{11 + l}:layer{l}", f"layer {l} local training: both updates ran, losses match",
                        fx_in, losses if None not in losses else None, expected, ev)
        row["loss_decreased"] = (None not in losses and losses[1] < losses[0])
        row["passed"] = row["passed"] and row["loss_decreased"]

    # Persistent state: final parameters equal reference and the last revealed
    # W_new; and update 2 consumed the parameters written by update 1.
    for l in (1, 2):
        rep.check(f"T14:L{l}W_final", f"persistent weights after layer {l}", fx_in,
                  t.get(f"L{l}.W_final"), ref["final"][l - 1][0], ev,
                  emu["final"][l - 1][0])
        rep.check(f"T14:L{l}b_final", f"persistent biases after layer {l}", fx_in,
                  t.get(f"L{l}.b_final"), ref["final"][l - 1][1], ev,
                  emu["final"][l - 1][1])
    # z of update 2 recomputed (plaintext) from update-1's revealed W_new, b_new.
    if all(k in t for k in ("L1U1.W_new", "L1U1.b_new", "L1U2.z")):
        x_all = fx["x_pos"] + fx["x_neg"]
        z_from_state = [[sum(x_all[i][k] * t["L1U1.W_new"][k][j] for k in range(2))
                         + t["L1U1.b_new"][j] for j in range(3)] for i in range(2 * B)]
        rep.check("T14:state_consumed_L1", "layer-1 update 2 used update-1 state "
                  "(z_U2 == x W_new_U1 + b_new_U1)", fx_in, t["L1U2.z"], z_from_state, ev)
    if all(k in t for k in ("L2U1.W_new", "L2U1.b_new", "L2U2.z", "L1.norm")):
        x2 = t["L1.norm"]
        z_from_state = [[sum(x2[i][k] * t["L2U1.W_new"][k][j] for k in range(3))
                         + t["L2U1.b_new"][j] for j in range(2)] for i in range(2 * B)]
        rep.check("T14:state_consumed_L2", "layer-2 update 2 used update-1 state",
                  fx_in, t["L2U2.z"], z_from_state, ev)

    # Inference.
    rep.check("T16:scores", "two-candidate inference score = g1 + g2", fx_in,
              t.get("INF.score"), ref["inference"]["score_pos"] + ref["inference"]["score_neg"], ev)
    rep.check("T16:decision", "positive candidate wins for each example", fx_in,
              t.get("INF.pos_wins"), ref["inference"]["pos_wins"], ev, tolerance=0.0)

    # Numerical stability: finite, inside the sfix(16,31) range, no error lines.
    all_values = [v for key, val in t.items() for v in flat(val)]
    bound = 2 ** 15
    stable = (bool(all_values) and all(math.isfinite(v) for v in all_values)
              and max(abs(v) for v in all_values) < bound / 2 and not any(
                  re.search(r"error|exception|abort|nan\b|inf\b", w, re.I)
                  for w in warnings))
    rep.rows.append({
        "test_id": "T15:stability", "description": "all revealed values finite and "
        "well inside +-2^15; no error lines in logs", "fixture": fx_in,
        "expected": f"|v| < {bound // 2}, finite", "actual":
        f"n={len(all_values)}, max|v|={max(abs(v) for v in all_values):.6g}",
        "max_abs_error": None, "max_rel_error": None, "tolerance": None,
        "evidence": ev, "passed": stable, "log_warnings": warnings})

    # Production mode: only aggregates may be opened.
    if prod_log:
        p, p_warn = parse_log(prod_log)
        extra = [k for k in p if not k.startswith("AGG.")]
        row = rep.check("T17:prod_losses", "prod mode: aggregate local losses",
                        fx_in, [p.get("AGG.layer1_loss"), p.get("AGG.layer2_loss")]
                        if "AGG.layer1_loss" in p else None,
                        [ref["layers"][0]["updates"][-1]["loss"],
                         ref["layers"][1]["updates"][-1]["loss"]], str(prod_log))
        rep.rows.append({
            "test_id": "T17:prod_disclosure", "description": "prod mode opens ONLY "
            "AGG.* aggregates (no activations/goodness/weights/gradients)",
            "fixture": fx_in, "expected": "only AGG.layer1_loss, AGG.layer2_loss, "
            "AGG.pos_wins", "actual": sorted(p), "max_abs_error": None,
            "max_rel_error": None, "tolerance": None, "evidence": str(prod_log),
            "passed": not extra and set(p) == {"AGG.layer1_loss", "AGG.layer2_loss",
                                               "AGG.pos_wins"}})
        rep.rows.append({
            "test_id": "T17:prod_wins", "description": "prod mode: aggregate "
            "correct-candidate count", "fixture": fx_in,
            "expected": sum(ref["inference"]["pos_wins"]),
            "actual": p.get("AGG.pos_wins"), "max_abs_error": None,
            "max_rel_error": None, "tolerance": None, "evidence": str(prod_log),
            "passed": p.get("AGG.pos_wins") == sum(ref["inference"]["pos_wins"])})
    return rep


def step_inputs(ref, layer, update):
    """Parameters and inputs entering update `update` of `layer` along the
    float reference trajectory (for finite-difference gradients)."""
    fx = REF.FIXTURE
    if layer == 1:
        x_pos, x_neg = fx["x_pos"], fx["x_neg"]
        W, b = fx["W1"], fx["b1"]
    else:
        x_pos = ref["layers"][0]["norm_pos"]
        x_neg = ref["layers"][0]["norm_neg"]
        W, b = fx["W2"], fx["b2"]
    if update == 2:
        prev = ref["layers"][layer - 1]["updates"][0]
        W, b = prev["W"], prev["b"]
    return W, b, x_pos, x_neg


def render(rep):
    lines = [f"{'test':<26}{'max_abs_err':>13}{'max_rel_err':>13}{'tol':>11}  result"]
    for row in rep.rows:
        def fmt(v):
            return "-" if v is None else f"{v:.3e}"
        lines.append(f"{row['test_id']:<26}{fmt(row['max_abs_error']):>13}"
                     f"{fmt(row['max_rel_error']):>13}{fmt(row['tolerance']):>11}  "
                     f"{'PASS' if row['passed'] else 'FAIL'}")
    failed = [r["test_id"] for r in rep.rows if not r["passed"]]
    lines.append(f"tests={len(rep.rows)} failed={len(failed)}")
    return "\n".join(lines), failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-log", type=Path, required=True)
    parser.add_argument("--components-log", type=Path)
    parser.add_argument("--prod-log", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--report-only", action="store_true",
                        help="never fail; used for tolerance calibration")
    args = parser.parse_args()
    rep = verify(args.train_log, args.components_log, args.prod_log, args.report_only)
    text, failed = render(rep)
    print(text)
    if args.json_out:
        args.json_out.write_text(json.dumps(rep.rows, indent=1, default=str) + "\n")
    if failed and not args.report_only:
        sys.exit(1)


if __name__ == "__main__":
    main()
