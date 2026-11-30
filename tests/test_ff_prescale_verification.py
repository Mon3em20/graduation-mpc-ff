"""Tests for scripts/verify/verify_ff_prescale.py with synthetic run directories.

Synthetic logs are produced from the fixed-point EMULATOR / seeded Python draws (never from MPC
output).  They must pass; deliberately broken variants (typical implementation bugs) must fail."""
import json
import math
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
import ff_prescale_reference as R  # noqa: E402
import verify_ff_prescale as V  # noqa: E402


def fmt(value):
    if value is None:
        return "NaN"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(fmt(v) for v in value) + "]"
    return repr(round(float(value), 7)) if isinstance(value, float) else repr(value)


def write_run(directory, name, values):
    d = Path(directory) / name
    d.mkdir(parents=True)
    (d / "run_stdout.log").write_text("\n".join(f"{k}={fmt(v)}" for k, v in values.items()) + "\n")


def synthetic_model(seed=5):
    rng = random.Random(seed)
    return {"W1": [[rng.uniform(-.04, .04) for _ in range(128)] for _ in range(784)],
            "b1": [rng.uniform(-.03, .03) for _ in range(128)],
            "W2": [[rng.uniform(-.1, .1) for _ in range(128)] for _ in range(128)],
            "b2": [rng.uniform(-.1, .1) for _ in range(128)]}


def synthetic_images(model_seed=6, k=2):
    rng = random.Random(model_seed)
    return {"indices": list(range(k)), "labels": [3, 8][:k],
            "images": [[R.q(rng.random()) if rng.random() < .2 else 0.0 for _ in range(784)] for _ in range(k)]}


class Fixture:
    """Builds a complete synthetic run tree once (the emulation is the slow part)."""
    model = synthetic_model()
    images = synthetic_images()

    @classmethod
    def values(cls):
        v = {}
        n = {}
        for i, (name, row) in enumerate(R.NORM_CASES):
            n[f"N.v1.{i}"] = R.emulate_v1(row)
            n[f"N.v0.{i}"] = None if name == "single_max_region_1000" else R.emulate_v0(row)
        v["norm"] = n
        grid, rs = R.SOFTPLUS_GRID, R.RSQRT_GRID
        v["math"] = {
            "M.softplus": [R.softplus(u) for u in grid], "M.sigmoid": [R.sigmoid(u) for u in grid],
            "M.rs_y0": [R.q(1 / math.sqrt(x) * 1.0003) for x in rs],
            "M.rs_newton": [R.q(1 / math.sqrt(x)) for x in rs],
            "M.rs_invertsqrt": [R.q(1 / math.sqrt(x) * 1.003) for x in rs],
            "M.am_out": [R.argmax_first(r) for r in R.ARGMAX_ROWS]}
        v["negative_mapping"] = {
            "G.y": R.MAPPING_Y, "G.r": R.MAPPING_R,
            "G.neg": [R.negative_label(a, b) for a, b in zip(R.MAPPING_Y, R.MAPPING_R)]}
        rng = random.Random(7)
        offs = [rng.randint(1, 9) for _ in range(R.N_RANDOM)]
        neg = [R.negative_label(y, r) for y, r in zip(R.RANDOM_Y, offs)]
        agg = {"AGG.violations": 0, "AGG.in_range": R.N_RANDOM, "AGG.failures": 0}
        v["negative_diag"] = {"G.y": R.RANDOM_Y, "G.neg": neg, "G.offsets": offs,
                              **agg, "G.hist": [offs.count(k) for k in range(1, 10)]}
        v["negative_prod"] = dict(agg)
        rows = [R.add_label(cls.images["images"][k], cls.images["labels"][k]) for k in range(2)]
        rows += [R.add_label(cls.images["images"][k], R.negative_label(cls.images["labels"][k], r))
                 for k, r in enumerate((3, 7))]
        g, nrm = R.forward_layers([[R.q(x) for x in r] for r in rows], R.quantize_params(cls.model), "fixed")
        v["forward"] = {"F.g1": g[0], "F.g2": g[1], "F.norm2": nrm[1],
                        "F.norm1_row0_first16": nrm[0][0][:16],
                        "F.norm1_sumsq": [sum(x * x for x in r) for r in nrm[0]]}
        inf = {}
        preds = []
        for k in range(2):
            sc = R.candidate_scores([R.q(x) for x in cls.images["images"][k]], R.quantize_params(cls.model), "fixed")
            inf[f"I.score.{k}"] = sc
            preds.append(R.argmax_first(sc))
        inf["I.pred"] = preds
        v["infer"] = inf
        v["infer_prod"] = {"AGG.pred": preds}
        return v


_CACHE = {}


def build(mutate=None):
    if "v" not in _CACHE:
        _CACHE["v"] = Fixture.values()
    values = json.loads(json.dumps(_CACHE["v"]))      # deep copy (None -> null ok)
    if mutate:
        mutate(values)
    tmp = tempfile.TemporaryDirectory()
    runs = Path(tmp.name) / "runs"
    for name, vals in values.items():
        write_run(runs, name, vals)
    mpath, ipath = Path(tmp.name) / "model.json", Path(tmp.name) / "images.json"
    mpath.write_text(json.dumps(Fixture.model))
    ipath.write_text(json.dumps(Fixture.images))
    return tmp, types.SimpleNamespace(run_dir=runs, model=mpath, images=ipath, k=2)


def failures(mutate=None):
    tmp, args = build(mutate)
    with tmp:
        rep = V.verify_all(args)
    return {r["test_id"] for r in rep.rows if not r["passed"]}, rep


class VerificationTests(unittest.TestCase):
    def test_correct_synthetic_runs_pass(self):
        failed, rep = failures()
        self.assertEqual(failed, set())
        ids = {r["test_id"].split(":")[0] for r in rep.rows}
        self.assertTrue({"P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "P10"} <= ids)

    def test_rows_carry_required_evidence_fields(self):
        _, rep = failures()
        for r in rep.rows:
            for key in ("test_id", "fixture", "expected", "actual", "max_abs_error", "tolerance",
                        "evidence", "passed"):
                self.assertIn(key, r)

    def test_normalisation_error_is_caught(self):
        def bug(v):
            v["norm"]["N.v1.14"][0] += 12 * R.ULP
        self.assertTrue(any(t.startswith("P01:v1:") for t in failures(bug)[0]))

    def test_old_scheme_not_collapsing_is_reported(self):
        def bug(v):   # if v0 stopped collapsing, the documented defect characterisation would be stale
            v["norm"]["N.v0.2"] = R.emulate_v1(R.NORM_CASES[2][1])
        self.assertIn("P01:v0_defect:single_2^-9", failures(bug)[0])

    def test_softplus_error_is_caught(self):
        def bug(v):
            v["math"]["M.softplus"][30] += 1e-3
        self.assertIn("P02:M.softplus:|u|<=8", failures(bug)[0])

    def test_argmax_tie_rule_is_enforced(self):
        def bug(v):
            v["math"]["M.am_out"][1] = 4       # last of the tie instead of first
        self.assertIn("P08:argmax", failures(bug)[0])

    def test_negative_equal_to_true_label_is_caught(self):
        def bug(v):
            v["negative_mapping"]["G.neg"][5] = v["negative_mapping"]["G.y"][5]
        failed = failures(bug)[0]
        self.assertIn("P09:never_equal_true", failed)
        self.assertIn("P09:mapping", failed)

    def test_biased_offsets_are_caught(self):
        def bug(v):
            d = v["negative_diag"]
            d["G.offsets"] = [5 if i % 3 == 0 else o for i, o in enumerate(d["G.offsets"])]
            d["G.neg"] = [R.negative_label(y, r) for y, r in zip(d["G.y"], d["G.offsets"])]
            d["G.hist"] = [d["G.offsets"].count(k) for k in range(1, 10)]
        self.assertIn("P10:offset_uniform", failures(bug)[0])

    def test_nonzero_violation_count_is_caught(self):
        def bug(v):
            v["negative_diag"]["AGG.violations"] = 1
        self.assertIn("P10:violations", failures(bug)[0])

    def test_prod_negative_mode_leaking_labels_is_caught(self):
        def bug(v):
            v["negative_prod"]["G.neg"] = [1, 2, 3]
        self.assertIn("P10:prod_disclosure", failures(bug)[0])

    def test_forward_goodness_error_is_caught(self):
        def bug(v):
            v["forward"]["F.g2"][0] += 0.01
        self.assertIn("P05:g2", failures(bug)[0])

    def test_inference_score_error_and_wrong_prediction_are_caught(self):
        def bug(v):
            v["infer"]["I.score.0"][2] += 0.02
        self.assertIn("P07:scores:0", failures(bug)[0])

        def bug2(v):
            v["infer"]["I.pred"][0] = (v["infer"]["I.pred"][0] + 1) % 10
            v["infer_prod"]["AGG.pred"] = v["infer"]["I.pred"]
        self.assertIn("P07:prediction", failures(bug2)[0])

    def test_prod_inference_leaking_scores_is_caught(self):
        def bug(v):
            v["infer_prod"]["I.score.0"] = [0.0] * 10
        self.assertIn("P07:prod_disclosure", failures(bug)[0])

    def test_parse_log_handles_nan(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.log"
            p.write_text("N.v0.5=[NaN, 0, 1]\nAGG.pred=[1, 2]\nTime = 1\n")
            values, warnings = V.parse_log(p)
            self.assertEqual(values["N.v0.5"], [None, 0, 1])
            self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
