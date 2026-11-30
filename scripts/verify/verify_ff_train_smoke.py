"""Verify SECURE-FF-TRAIN-SMOKE-v1 MPC logs against the independent references.

Needs numpy (use the project venv python).  Layout of --run-dir (written by ff_train_smoke_experiment.py):
  sampler_det/ sampler_bits/ sampler_dist/ embed_det/ embed_rand/ embed_prod_{zeros,nines,mixed}/
  S1_init_L12/ ... S8_...   each with run_stdout.log (+ optional <scenario>_reps/rep_<k>.log repeats)
Every test row records fixture, expected, actual, absolute error, ulp error, tolerance, evidence, pass/fail.
Tolerances (TOLERANCE_ULPS) are calibrated from 10 independent real runs (calibration/), rule
max(4, ceil(2 x worst)) ulp; statistical tests use p = 0.001 critical values.  Characterisation rows
(update-resolution metrics) are reported but are not pass/fail targets.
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
import numpy as np  # noqa: E402
import ff_train_smoke_reference as R  # noqa: E402

ULP = R.ULP
LINE = re.compile(r"^([A-Za-z0-9_.]+)=(.*)$")
PREFIXES = ("S", "B", "E", "T", "AGG")

# ulp tolerances by class, calibrated from 80 independent real MPC executions (2 full runs x
# scenarios S1..S4 x 10 repeats; results/mpc/ff/training_smoke/SECURE-FF-TRAIN-SMOKE-v1/calibration/
# calibration_summary.json).  Worst observed (ulp): G 9.03, U 7.02, L 1.98, R 1.84.
# Rule: max(4, ceil(2 x worst)).  G goodness, U softplus/sigmoid, L loss (all vs the sfix emulator),
# R max error of the W / b update vs the emulator's expected (unrounded) step: stochastic rounding alone
# is <= 1 ulp, the rest is propagated error of dW'.
TOLERANCE_ULPS = {"G": 19, "U": 15, "L": 4, "R": 4}


def parse_log(path):
    values = {}
    for raw in Path(path).read_text(errors="replace").splitlines():
        m = LINE.match(raw.strip())
        if m and m.group(1).split(".")[0] in PREFIXES:
            values[m.group(1)] = ast.literal_eval(m.group(2).replace("NaN", "None"))
    return values


class Report:
    def __init__(self):
        self.rows = []

    def add(self, test_id, description, fixture, expected, actual, evidence, error=None, passed=None,
            tolerance=0.0, unit="abs", extra=None):
        row = {"test_id": test_id, "description": description, "fixture": fixture,
               "expected": expected, "actual": actual, "max_abs_error": error,
               "max_ulp_error": None if error is None or unit != "abs" else error / ULP,
               "unit": unit, "tolerance": tolerance, "evidence": str(evidence), "passed": bool(passed)}
        if extra:
            row.update(extra)
        self.rows.append(row)
        return row

    def exact(self, test_id, description, fixture, expected, actual, evidence, extra=None):
        return self.add(test_id, description, fixture, expected, actual, evidence,
                        error=0.0 if expected == actual else 1.0, passed=expected == actual, extra=extra)

    def ulp(self, test_id, description, fixture, expected, actual, evidence, tol_class, extra=None):
        tol = TOLERANCE_ULPS[tol_class] * ULP
        err = None if actual is None else float(np.max(np.abs(np.asarray(actual, dtype=float)
                                                              - np.asarray(expected, dtype=float))))
        return self.add(test_id, description, fixture, _short(expected), _short(actual), evidence,
                        error=err, passed=err is not None and err <= tol, tolerance=tol, extra=extra)


def _short(a):
    a = np.asarray(a)
    return a.tolist() if a.size <= 64 else {"shape": list(a.shape), "first8": a.ravel()[:8].tolist()}


# ---------------------------------------------------------------------------
# A. negative embedding
# ---------------------------------------------------------------------------
def verify_embed(rep, d, kind, label_pattern=None):
    log = d / "run_stdout.log"
    v = parse_log(log)
    n = 90
    if kind == "prod":
        extra = [k for k in v if not k.startswith("AGG.")]
        for key in ("one_active", "index_ok", "neg_differs", "tail_ok"):
            rep.exact(f"A07:{d.name}:{key}", f"production embedding integrity counter {key} (secret count)",
                      f"90 rows, labels={label_pattern}", n, v.get(f"AGG.{key}"), log)
        rep.exact(f"A07:{d.name}:failures", "sampler failures (secret count)", "90 rows", 0, v.get("AGG.failures"), log)
        rep.exact(f"A07:{d.name}:disclosure", "only the 5 AGG counters are opened", "prod",
                  ["AGG.failures", "AGG.index_ok", "AGG.neg_differs", "AGG.one_active", "AGG.tail_ok"],
                  sorted(v) if not extra else sorted(v), log)
        return
    y, r, yneg = v["E.y"], v["E.r"], v["E.yneg"]
    oh = v["E.onehot_neg"]
    xneg = np.asarray(v["E.xneg"]).reshape(n, 784)
    xpos = np.asarray(v["E.xpos"]).reshape(n, 784)
    images = np.asarray(R.EMBED_IMAGES)
    refs = [R.embed_reference(R.EMBED_IMAGES[i], y[i], r[i]) for i in range(n)]
    tag = f"A:{kind}"
    if kind == "det":
        rep.exact("A05:all_90_combinations", "the 90 (label, offset) pairs cover every combination exactly once",
                  "y=0..9 x r=1..9", sorted((a, b) for a, b in zip(R.EMBED_Y, R.EMBED_R)),
                  sorted(zip(y, r)), log)
    else:
        rep.add("A06:offsets_in_range", "secure offsets in 1..9 and never 0", "secure sampler, 90 draws",
                "1..9", sorted(set(r)), log, error=0.0, passed=min(r) >= 1 and max(r) <= 9)
        rep.exact("A06:no_failures", "sampler failure flags", "90 draws", [0] * n, v["E.fail"], log)
    rep.exact(f"A01:{kind}:negative_label", "y- == (y + r) mod 10 for every row", "90 rows",
              [x["yneg"] for x in refs], yneg, log)
    rep.add(f"A02:{kind}:never_equal_true", "negative label differs from the true label (all 90)", "90 rows",
            0, sum(a == b for a, b in zip(y, yneg)), log, error=0.0,
            passed=all(a != b for a, b in zip(y, yneg)) and 0 <= min(yneg) and max(yneg) <= 9)
    rep.exact(f"A01:{kind}:onehot", "secret one-hot equals the reference one-hot (all 90)", "90 rows",
              [x["onehot_neg"] for x in refs], oh, log)
    rep.add(f"A03:{kind}:exactly_one_active", "one-hot has exactly one active element, at index y-",
            "90 rows", "sum=1, argmax=y-", [sum(row) for row in oh][:3], log, error=0.0,
            passed=all(sum(row) == 1 and row[yn] == 1 for row, yn in zip(oh, yneg)))
    head_neg = xneg[:, :10]
    rep.add(f"A08:{kind}:head_overwritten", "first ten features replaced by the one-hot (originals were neither 0 nor 1)",
            "images with head = 0.25 + (j+1)/64", "head == one-hot", head_neg[0].tolist(), log, error=0.0,
            passed=bool(np.array_equal(head_neg, np.asarray(oh, dtype=float)))
            and bool(np.all(images[:, :10] > 0.25)) and bool(np.all(images[:, :10] < 1.0)))
    tail_err = float(np.max(np.abs(xneg[:, 10:] - images[:, 10:])))
    rep.add(f"A04:{kind}:tail_unchanged", "pixels 10.. of the negative row equal the image (print precision 5e-8)",
            "90 images", 0.0, tail_err, log, error=tail_err, passed=tail_err <= 1e-6, tolerance=1e-6)
    full = max(float(np.max(np.abs(xneg - np.asarray([x["xneg"] for x in refs])))),
               float(np.max(np.abs(xpos - np.asarray([x["xpos"] for x in refs])))))
    rep.add(f"A09:{kind}:full_rows", "complete negative AND positive input rows equal the Python reference",
            "90 rows x 784", 0.0, full, log, error=full, passed=full <= 1e-6, tolerance=1e-6)


def verify_embed_cost(rep, runs):
    sets = {}
    for name in ("embed_prod_zeros", "embed_prod_nines", "embed_prod_mixed"):
        out = (runs / name / "run_stdout.log")
        if out.exists():
            text = out.read_text()
            m = re.search(r"Data sent = ([\d.]+) MB in ~(\d+) rounds", text)
            g = re.search(r"Global data sent = ([\d.]+) MB", text)
            if m and g:
                sets[name] = (m.group(1), m.group(2), g.group(1))
    if len(sets) == 3:
        rep.add("A10:data_independent_cost", "communication and rounds of the production embedding do not depend on the labels",
                "labels all 0 / all 9 / mixed", "identical", sets, runs / "embed_prod_*/run_stdout.log",
                error=0.0, passed=len(set(sets.values())) == 1)


# ---------------------------------------------------------------------------
# B. sampler
# ---------------------------------------------------------------------------
def verify_sampler(rep, runs):
    d = runs / "sampler_det"
    if d.exists():
        v = parse_log(d / "run_stdout.log")
        cases = R.det_cases()
        n = len(cases)
        exp = [R.select_reference(c) for c in cases]
        rep.exact("B01:selection_r", f"first-accepted selection, {n} deterministic cases (all 256 first bytes, "
                  "every first-accept position, all-rejected, random)", f"{n} cases",
                  [e[0] for e in exp], v["S.r"], d / "run_stdout.log")
        rep.exact("B01:selection_fail", "failure flag (all 10 candidates rejected) and fallback r = 1", f"{n} cases",
                  [e[1] for e in exp], v["S.fail"], d / "run_stdout.log")
        acc_ok = all(v[f"S.accept.{t}"] == [R.candidate(c[t])[0] for c in cases] for t in range(R.TRIES))
        cand_ok = all([x for x, c in zip(v[f"S.cand.{t}"], cases) if c[t] < 252]
                      == [R.candidate(c[t])[1] for c in cases if c[t] < 252] for t in range(R.TRIES))
        rep.add("B01:candidate_arithmetic", "in-MPC accept bit and r = 1 + u mod 9 for every candidate byte",
                "all 10 tries of all cases", "equal", "equal" if acc_ok and cand_ok else "mismatch",
                d / "run_stdout.log", error=0.0, passed=acc_ok and cand_ok)
        first = [e[2] for e in exp]
        rep.add("B01:coverage", "the deterministic cases exercise first-accept at every try 0..9 and the fallback",
                "det cases", "tries 0..9 and None", sorted({f for f in first if f is not None}) + ([None] if None in first else []),
                d / "run_stdout.log", error=0.0, passed=set(range(R.TRIES)) <= set(first) and None in first)
    d = runs / "sampler_bits"
    if d.exists():
        v = parse_log(d / "run_stdout.log")
        n = len(v["B.0.0"])
        rows = [[v[f"B.{t}.{i}"][k] for t in range(R.TRIES) for i in range(R.N_BITS)] for k in range(n)]
        st = R.bit_statistics(rows)
        for key in ("z_bias", "z_pair", "z_serial"):
            rep.add(f"B03:{key}", {"z_bias": "per-position bias of the 80 random-bit positions",
                                  "z_pair": "pairwise independence of all 3160 position pairs",
                                  "z_serial": "lag-1 serial correlation per position"}[key],
                    f"{n} samples x 80 bits, family-wise p=0.001", f"|z| < {st['critical_z']:.2f}", round(st[key], 3),
                    d / "run_stdout.log", error=st[key], passed=st[key] < st["critical_z"],
                    tolerance=st["critical_z"], unit="z")
        rep.add("B03:no_repeated_samples", "no two 80-bit samples are identical (fresh bits per label/try)",
                f"{n} samples", 0, st["duplicates"], d / "run_stdout.log", error=0.0, passed=st["duplicates"] == 0)
        rep.add("B03:ones_fraction", "overall fraction of ones", f"{n * 80} bits", 0.5, st["ones_fraction"],
                d / "run_stdout.log", error=abs(st["ones_fraction"] - 0.5),
                passed=abs(st["ones_fraction"] - 0.5) < 5 * math.sqrt(0.25 / (n * 80)), unit="frac")
    d = runs / "sampler_dist"
    if d.exists():
        v = parse_log(d / "run_stdout.log")
        h = v["S.hist"]
        chi = R.chi_square_uniform_counts(h)
        rep.add("B04:dist_chi_square", "chi-square(8 dof) of 9,000 secure offsets, p=0.001 critical 26.12", "9000 draws",
                "uniform", h, d / "run_stdout.log", error=chi, passed=chi < 26.124, tolerance=26.124, unit="chi2",
                extra={"chi_square": chi})
        rep.exact("B04:dist_failures", "rejection failures", "9000 draws", 0, v["S.failures"], d / "run_stdout.log")


# ---------------------------------------------------------------------------
# C. training scenarios
# ---------------------------------------------------------------------------
def load_fixtures(fx):
    scen = json.loads((fx / "scenarios.json").read_text())
    batch = json.loads((fx / "batch.json").read_text())
    return scen, batch


def update_metrics(mpc_new, old, ref_delta, exp_delta):
    d_mpc = old - mpc_new
    pr = np.abs(exp_delta) / ULP
    p = pr - np.floor(pr)
    predicted_rms = float(np.sqrt(np.mean(p * (1 - p)))) * ULP
    err_exp = d_mpc - exp_delta
    rms_obs = float(np.sqrt(np.mean(err_exp ** 2)))
    se = rms_obs / math.sqrt(err_exp.size)
    return {
        "max_err_vs_expected_ulp": float(np.max(np.abs(err_exp)) / ULP),
        "rms_err_vs_expected_ulp": rms_obs / ULP, "predicted_rounding_rms_ulp": predicted_rms / ULP,
        "rms_ratio_observed_over_predicted": rms_obs / predicted_rms if predicted_rms else None,
        "mean_error_z": float(np.mean(err_exp) / se) if se else 0.0,
        "max_err_vs_float_ulp": float(np.max(np.abs(d_mpc - ref_delta)) / ULP),
        "cosine_vs_float": float(np.sum(d_mpc * ref_delta) / (np.linalg.norm(d_mpc) * np.linalg.norm(ref_delta))),
        "rel_l2_err_vs_float": float(np.linalg.norm(d_mpc - ref_delta) / np.linalg.norm(ref_delta)),
        "ref_max_abs_ulp": float(np.max(np.abs(ref_delta)) / ULP),
        "ref_rms_ulp": float(np.sqrt(np.mean(ref_delta ** 2)) / ULP),
        "sub_resolution_fraction": float(np.mean(np.abs(ref_delta) < 0.5 * ULP)),
        "mpc_zero_update_fraction": float(np.mean(d_mpc == 0)),
    }


def scenario_reference(name, spec, fx, batch, offsets):
    model = json.loads((fx / spec["model"]).read_text())
    layers = spec["program_args"][2][1:]            # "L12" -> "12", "L1" -> "1"
    args = (model, batch["images"][:spec["batch_size"]], np.asarray(batch["labels"][:spec["batch_size"]]),
            np.asarray(offsets), layers)
    return model, R.train_step(*args), R.train_step(*args, fixed="expected"), layers


def verify_scenario(rep, name, runs, fx, scen, batch):
    spec = scen[name]
    d = runs / name
    log = d / "run_stdout.log"
    v = parse_log(log)
    prod = spec["program_args"][1] == "prod"
    secure = spec["program_args"][4] == "secure"
    n = spec["batch_size"]
    if prod:
        extras = [k for k in v if not k.startswith("AGG.")]
        want = sorted([f"AGG.loss_L{l}" for l in spec["program_args"][2][1:]] + ["AGG.failures"])
        rep.exact(f"C09:{name}:disclosure", "production mode opens exactly AGG.loss_<layer> and AGG.failures",
                  spec["stage"], want, sorted(v), log)
        rep.add(f"C09:{name}:only_aggregates", "no non-aggregate value opened", spec["stage"], [], extras, log,
                error=0.0, passed=not extras)
        rep.add(f"C09:{name}:no_failures", "sampler failures", spec["stage"], 0, v.get("AGG.failures"), log,
                error=0.0, passed=v.get("AGG.failures") == 0)
        layers = spec["program_args"][2][1:]
        if not secure:
            _, ref, exp, _ = scenario_reference(name, spec, fx, batch, batch["fixed_offsets"][:n])
            for l in layers:
                rep.ulp(f"C08:{name}:loss_L{l}", f"batch-mean local loss of layer {l} (production aggregate) vs emulator",
                        spec["stage"], exp[f"L{l}"]["loss"], v[f"AGG.loss_L{l}"], log, "L",
                        extra={"float_reference": ref[f"L{l}"]["loss"]})
        else:
            model = json.loads((fx / spec["model"]).read_text())
            rng = np.random.default_rng(2026)
            draws = {l: [] for l in layers}
            for _ in range(200):
                off = rng.integers(1, 10, size=n)
                out = R.train_step(model, batch["images"][:n], np.asarray(batch["labels"][:n]), off, layers)
                for l in layers:
                    draws[l].append(out[f"L{l}"]["loss"])
            for l in layers:
                mean, std = float(np.mean(draws[l])), max(float(np.std(draws[l])), 4 * ULP)
                val = v[f"AGG.loss_L{l}"]
                z = (val - mean) / std
                rep.add(f"C08:{name}:loss_L{l}_matches_random_negative_distribution",
                        f"secure-random-negative loss of layer {l} vs 200 reference draws of uniform incorrect labels "
                        f"(mean {mean:.5f}, std {std:.5f}); |z| < 5", spec["stage"], [mean, std], val, log,
                        error=abs(z), passed=abs(z) < 5.0, tolerance=5.0, unit="z")
        return
    offsets = v["T.offsets"]
    rep.exact(f"C01:{name}:labels_echo", "secret labels equal the batch labels", spec["stage"],
              batch["labels"][:n], v["T.labels"], log)
    if secure:
        rep.add(f"C02:{name}:secure_offsets", "secure-sampler offsets in 1..9, no failure", spec["stage"], "1..9",
                [min(offsets), max(offsets)], log, error=0.0,
                passed=min(offsets) >= 1 and max(offsets) <= 9 and sum(v["T.fail"]) == 0)
    else:
        rep.exact(f"C02:{name}:supplied_offsets", "supplied fixed offsets echoed", spec["stage"],
                  batch["fixed_offsets"][:n], offsets, log)
    model, ref, exp, layers = scenario_reference(name, spec, fx, batch, offsets)
    for l in layers:
        key, L = f"T.L{l}", f"L{l}"
        rep.ulp(f"C03:{name}:{L}:goodness", f"layer-{l} goodness of 2B rows vs fixed-point emulator", spec["stage"],
                exp[L]["g"], v[key + ".g"], log, "G",
                extra={"float_reference_max_ulp": float(np.max(np.abs(np.asarray(v[key + '.g']) - ref[L]['g'])) / ULP)})
        rep.ulp(f"C04:{name}:{L}:softplus", f"layer-{l} softplus terms vs emulator", spec["stage"],
                exp[L]["softplus"], v[key + ".softplus"], log, "U")
        rep.ulp(f"C04:{name}:{L}:sigmoid", f"layer-{l} sigmoid vs emulator", spec["stage"],
                exp[L]["sigmoid"], v[key + ".sigmoid"], log, "U")
        rep.ulp(f"C05:{name}:{L}:loss", f"layer-{l} local loss (mean pos + mean neg) vs emulator", spec["stage"],
                exp[L]["loss"], v[key + ".loss"], log, "L",
                extra={"float_reference": ref[L]["loss"]})
        wkey = "W1" if l == "1" else "W2"
        bkey = "b1" if l == "1" else "b2"
        old_w, old_b = exp["initial"][wkey], exp["initial"][bkey]
        if l == "2" and "1" in layers:        # layer 2 starts from its own initial parameters
            old_w, old_b = exp["initial"]["W2"], exp["initial"]["b2"]
        new_w = np.asarray(v[key + ".W_new"]).reshape(old_w.shape)
        new_b = np.asarray(v[key + ".b_new"])
        mw = update_metrics(new_w, old_w, ref[L]["delta_W"], exp[L]["delta_W"])
        mb = update_metrics(new_b, old_b, ref[L]["delta_b"], exp[L]["delta_b"])
        rep.add(f"C06:{name}:{L}:W_update_vs_rounding_model",
                "|W_old - W_new - expected step| <= 1 ulp + propagated error: max error vs emulator expectation (ulp)",
                spec["stage"], "<= tolerance", round(mw["max_err_vs_expected_ulp"], 3), log,
                error=mw["max_err_vs_expected_ulp"] * ULP, passed=mw["max_err_vs_expected_ulp"] <= TOLERANCE_ULPS["R"],
                tolerance=TOLERANCE_ULPS["R"] * ULP, extra=mw)
        ratio = mw["rms_ratio_observed_over_predicted"]
        rep.add(f"C06:{name}:{L}:W_rounding_noise_matches_model",
                "observed rms of the update error / rms predicted by unbiased stochastic rounding", spec["stage"],
                "0.9 .. 1.1", ratio, log, error=abs(ratio - 1.0), passed=0.9 <= ratio <= 1.1, tolerance=0.1, unit="ratio")
        rep.add(f"C06:{name}:{L}:W_update_unbiased", "mean signed update error (z-score, |z| < 4)", spec["stage"],
                "|z| < 4", mw["mean_error_z"], log, error=abs(mw["mean_error_z"]), passed=abs(mw["mean_error_z"]) < 4.0,
                tolerance=4.0, unit="z")
        rep.add(f"C07:{name}:{L}:b_update", "bias update error vs emulator expectation (ulp)", spec["stage"],
                "<= tolerance", round(mb["max_err_vs_expected_ulp"], 3), log, error=mb["max_err_vs_expected_ulp"] * ULP,
                passed=mb["max_err_vs_expected_ulp"] <= TOLERANCE_ULPS["R"], tolerance=TOLERANCE_ULPS["R"] * ULP,
                extra=mb)
        rep.add(f"C10:{name}:{L}:resolution_characterisation",
                "update resolution (CHARACTERISATION, not a pass/fail target): signal rms / max (ulp), sub-resolution fraction, "
                "single-step cosine with the exact update", spec["stage"], "n/a",
                {k: round(mw[k], 4) for k in ("ref_rms_ulp", "ref_max_abs_ulp", "sub_resolution_fraction",
                                              "mpc_zero_update_fraction", "cosine_vs_float", "rel_l2_err_vs_float")},
                log, error=None, passed=True)


def verify_repeats(rep, name, runs, fx, scen, batch):
    reps = sorted((runs / f"{name}_reps").glob("rep_*.log"))
    if len(reps) < 2:
        return
    spec = scen[name]
    n = spec["batch_size"]
    model, ref, exp, layers = scenario_reference(name, spec, fx, batch, batch["fixed_offsets"][:n])
    for l in layers:
        key, L = f"T.L{l}", f"L{l}"
        wkey = "W1" if l == "1" else "W2"
        old = exp["initial"][wkey]
        deltas = []
        for p in reps:
            v = parse_log(p)
            deltas.append(old - np.asarray(v[key + ".W_new"]).reshape(old.shape))
        mean = np.mean(deltas, axis=0)
        k = len(deltas)
        pr = np.abs(exp[L]["delta_W"]) / ULP
        p = pr - np.floor(pr)
        pred_single = float(np.sqrt(np.mean(p * (1 - p)))) * ULP
        err_single = float(np.mean([np.sqrt(np.mean((d - exp[L]["delta_W"]) ** 2)) for d in deltas]))
        err_mean = float(np.sqrt(np.mean((mean - exp[L]["delta_W"]) ** 2)))
        ratio = err_mean / (pred_single / math.sqrt(k))
        cos_single = float(np.mean([np.sum(d * ref[L]["delta_W"]) / (np.linalg.norm(d) * np.linalg.norm(ref[L]["delta_W"])) for d in deltas]))
        cos_mean = float(np.sum(mean * ref[L]["delta_W"]) / (np.linalg.norm(mean) * np.linalg.norm(ref[L]["delta_W"])))
        rep.add(f"C11:{name}:{L}:repeat_mean_converges",
                f"mean of {k} independent MPC executions (same negatives): error of the mean / (single-run rounding noise / sqrt(k)) "
                "-- 1.0 means unbiased stochastic rounding", spec["stage"], "0.8 .. 1.25", ratio, runs / f"{name}_reps",
                error=abs(ratio - 1.0), passed=0.8 <= ratio <= 1.25, tolerance=0.25, unit="ratio",
                extra={"runs": k, "single_run_rms_err_ulp": err_single / ULP, "mean_rms_err_ulp": err_mean / ULP,
                       "cosine_single_run": cos_single, "cosine_of_mean": cos_mean})


def verify_all(args):
    rep = Report()
    runs = args.run_dir
    fx = args.fixtures
    scen, batch = load_fixtures(fx)
    verify_sampler(rep, runs)
    for kind, name in (("det", "embed_det"), ("rand", "embed_rand")):
        if (runs / name).exists():
            verify_embed(rep, runs / name, kind)
    for pat in ("zeros", "nines", "mixed"):
        if (runs / f"embed_prod_{pat}").exists():
            verify_embed(rep, runs / f"embed_prod_{pat}", "prod", pat)
    verify_embed_cost(rep, runs)
    for name in sorted(scen):
        if (runs / name).exists():
            verify_scenario(rep, name, runs, fx, scen, batch)
            verify_repeats(rep, name, runs, fx, scen, batch)
    return rep


def render(rep):
    lines = [f"{'test':<62}{'max_abs/stat':>13}{'ulp':>9}{'tol':>9}  result"]
    for r in rep.rows:
        f = lambda x, fmt: "-" if x is None else fmt % x  # noqa: E731
        tol = r["tolerance"] / ULP if r["unit"] == "abs" else r["tolerance"]
        lines.append(f"{r['test_id'][:61]:<62}{f(r['max_abs_error'], '%.2e'):>13}{f(r['max_ulp_error'], '%.2f'):>9}"
                     f"{tol:>9.2f}  {'PASS' if r['passed'] else 'FAIL'}")
    failed = [r["test_id"] for r in rep.rows if not r["passed"]]
    lines.append(f"tests={len(rep.rows)} failed={len(failed)}")
    return "\n".join(lines), failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    rep = verify_all(args)
    text, failed = render(rep)
    print(text)
    if args.json_out:
        args.json_out.write_text(json.dumps(rep.rows, indent=1, default=str) + "\n")
    if failed and not args.report_only:
        sys.exit(1)


if __name__ == "__main__":
    main()
