"""Tests for scripts/verify/verify_ff_train_smoke.py using SYNTHETIC logs (emulator / seeded Python,
never MPC output).  Correct logs must pass; typical implementation bugs must be rejected."""
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
FIX = ROOT / "results" / "mpc" / "ff" / "training_smoke" / "SECURE-FF-TRAIN-SMOKE-v1" / "fixtures"
try:
    import numpy as np
    import ff_train_smoke_reference as R
    import verify_ff_train_smoke as V
except ImportError:  # pragma: no cover
    np = None


def fmt(v):
    if isinstance(v, np.ndarray):
        v = v.ravel().tolist()
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    if isinstance(v, float):
        return repr(round(float(v), 8))
    return repr(v)


def write_run(root, name, values):
    d = Path(root) / name
    d.mkdir(parents=True)
    (d / "run_stdout.log").write_text("\n".join(f"{k}={fmt(x)}" for k, x in values.items()) + "\n")
    return d


def stochastic(delta, rng):
    x = delta / R.ULP
    return (np.floor(x + rng.random(x.shape))) * R.ULP


class Synthetic:
    """Builds correct logs once; tests copy and mutate them."""
    cache = {}

    @classmethod
    def sampler(cls):
        cases = R.det_cases()
        exp = [R.select_reference(c) for c in cases]
        det = {"S.r": [e[0] for e in exp], "S.fail": [e[1] for e in exp]}
        for t in range(R.TRIES):
            det[f"S.accept.{t}"] = [R.candidate(c[t])[0] for c in cases]
            det[f"S.cand.{t}"] = [R.candidate(c[t])[1] for c in cases]
        rng = random.Random(11)
        n = 1500
        bits = {f"B.{t}.{i}": [rng.getrandbits(1) for _ in range(n)] for t in range(R.TRIES) for i in range(R.N_BITS)}
        counts = [0] * 9
        for _ in range(9000):
            counts[R.select_reference([rng.randrange(256) for _ in range(10)])[0] - 1] += 1
        return {"sampler_det": det, "sampler_bits": bits, "sampler_dist": {"S.hist": counts, "S.failures": 0}}

    @classmethod
    def embed(cls):
        rng = random.Random(5)
        out = {}
        for name, offs in (("embed_det", R.EMBED_R), ("embed_rand", [rng.randint(1, 9) for _ in range(90)])):
            refs = [R.embed_reference(R.EMBED_IMAGES[i], R.EMBED_Y[i], offs[i]) for i in range(90)]
            out[name] = {"E.y": R.EMBED_Y, "E.r": offs, "E.yneg": [x["yneg"] for x in refs],
                         "E.onehot_neg": [x["onehot_neg"] for x in refs],
                         "E.xneg": [v for x in refs for v in x["xneg"]], "E.xpos": [v for x in refs for v in x["xpos"]],
                         "E.fail": [0] * 90}
        agg = {"AGG.one_active": 90, "AGG.index_ok": 90, "AGG.neg_differs": 90, "AGG.tail_ok": 90, "AGG.failures": 0}
        for pat in ("zeros", "nines", "mixed"):
            out[f"embed_prod_{pat}"] = dict(agg)
        return out

    @classmethod
    def training(cls):
        scen = json.loads((FIX / "scenarios.json").read_text())
        batch = json.loads((FIX / "batch.json").read_text())
        n = 128
        rng = np.random.default_rng(4)
        out = {}
        for name in ("S1_init_L12", "S8_init_L12_prod_fixed"):
            spec = scen[name]
            model = json.loads((FIX / spec["model"]).read_text())
            offs = np.asarray(batch["fixed_offsets"])
            exp = R.train_step(model, batch["images"], np.asarray(batch["labels"]), offs, "12", fixed="expected")
            if name == "S8_init_L12_prod_fixed":
                out[name] = {"AGG.loss_L1": exp["L1"]["loss"], "AGG.loss_L2": exp["L2"]["loss"], "AGG.failures": 0}
                continue
            vals = {"T.labels": batch["labels"], "T.offsets": batch["fixed_offsets"], "T.fail": [0] * n}
            for L, wk, bk in (("L1", "W1", "b1"), ("L2", "W2", "b2")):
                e = exp[L]
                vals[f"T.{L}.g"] = e["g"]
                vals[f"T.{L}.softplus"] = e["softplus"]
                vals[f"T.{L}.sigmoid"] = e["sigmoid"]
                vals[f"T.{L}.loss"] = e["loss"]
                vals[f"T.{L}.W_new"] = exp["initial"][wk] - stochastic(e["delta_W"], rng)
                vals[f"T.{L}.b_new"] = exp["initial"][bk] - stochastic(e["delta_b"], rng)
            vals["AGG.loss_L1"], vals["AGG.loss_L2"], vals["AGG.failures"] = exp["L1"]["loss"], exp["L2"]["loss"], 0
            out[name] = vals
            cls.exp = exp
        return out

    @classmethod
    def get(cls):
        if "all" not in cls.cache:
            data = {**cls.sampler(), **cls.embed()}
            if (FIX / "scenarios.json").exists():
                data.update(cls.training())
            cls.cache["all"] = data
        return cls.cache["all"]


def build(mutate=None):
    data = {k: dict(v) for k, v in Synthetic.get().items()}
    if mutate:
        mutate(data)
    tmp = tempfile.TemporaryDirectory()
    runs = Path(tmp.name) / "runs"
    for name, vals in data.items():
        write_run(runs, name, vals)
    return tmp, types.SimpleNamespace(run_dir=runs, fixtures=FIX)


def failed(mutate=None):
    tmp, args = build(mutate)
    with tmp:
        rep = V.verify_all(args)
    return {r["test_id"] for r in rep.rows if not r["passed"]}, rep


@unittest.skipIf(np is None, "numpy not available (use the venv python)")
class VerificationTests(unittest.TestCase):
    def test_correct_synthetic_logs_pass(self):
        f, rep = failed()
        self.assertEqual(f, set())
        ids = {r["test_id"][:3] for r in rep.rows}
        self.assertTrue({"A01", "A02", "A03", "A04", "A05", "A07", "A08", "A09", "B01", "B03", "B04"} <= ids)

    def test_rows_carry_required_fields(self):
        _, rep = failed()
        for r in rep.rows:
            for k in ("test_id", "fixture", "expected", "actual", "max_abs_error", "tolerance", "evidence", "passed"):
                self.assertIn(k, r)

    # ---- embedding bugs ----
    def test_negative_equal_to_true_label_is_caught(self):
        def bug(d):
            e = dict(d["embed_det"])
            e["E.yneg"] = list(e["E.yneg"])
            e["E.yneg"][4] = e["E.y"][4]
            d["embed_det"] = e
        f, _ = failed(bug)
        self.assertIn("A02:det:never_equal_true", f)
        self.assertIn("A01:det:negative_label", f)

    def test_two_active_onehot_entries_are_caught(self):
        def bug(d):
            e = dict(d["embed_rand"])
            oh = [list(r) for r in e["E.onehot_neg"]]
            oh[7][(oh[7].index(1) + 1) % 10] = 1
            e["E.onehot_neg"] = oh
            d["embed_rand"] = e
        f, _ = failed(bug)
        self.assertIn("A03:rand:exactly_one_active", f)

    def test_head_not_overwritten_and_tail_altered_are_caught(self):
        def bug(d):
            e = dict(d["embed_det"])
            x = list(e["E.xneg"])
            for j in range(10):
                x[j] = R.EMBED_IMAGES[0][j]            # original head left in place
            e["E.xneg"] = x
            d["embed_det"] = e
        self.assertIn("A08:det:head_overwritten", failed(bug)[0])

        def bug2(d):
            e = dict(d["embed_det"])
            x = list(e["E.xneg"])
            x[784 * 3 + 500] += 0.5
            e["E.xneg"] = x
            d["embed_det"] = e
        f, _ = failed(bug2)
        self.assertIn("A04:det:tail_unchanged", f)
        self.assertIn("A09:det:full_rows", f)

    def test_prod_embedding_leak_and_counter_errors_are_caught(self):
        def bug(d):
            p = dict(d["embed_prod_mixed"])
            p["E.yneg"] = [1, 2, 3]
            p["AGG.index_ok"] = 89
            d["embed_prod_mixed"] = p
        f, _ = failed(bug)
        self.assertIn("A07:embed_prod_mixed:index_ok", f)

    def test_label_dependent_cost_is_caught(self):
        tmp, args = build()
        with tmp:
            for name, (data, rounds) in (("embed_prod_zeros", ("2.27", "138")), ("embed_prod_nines", ("2.27", "138")),
                                         ("embed_prod_mixed", ("2.30", "139"))):
                d = args.run_dir / name / "run_stdout.log"
                d.write_text(d.read_text() + f"Data sent = {data} MB in ~{rounds} rounds (party 0 only)\nGlobal data sent = 7.4 MB (all parties)\n")
            rep = V.verify_all(args)
            self.assertIn("A10:data_independent_cost", {r["test_id"] for r in rep.rows if not r["passed"]})

    # ---- sampler bugs ----
    def test_wrong_selection_and_missing_fallback_are_caught(self):
        def bug(d):
            s = dict(d["sampler_det"])
            s["S.r"] = list(s["S.r"])
            s["S.r"][300] = 1 + s["S.r"][300] % 9
            d["sampler_det"] = s
        self.assertIn("B01:selection_r", failed(bug)[0])

        def bug2(d):
            s = dict(d["sampler_det"])
            s["S.fail"] = [0] * len(s["S.fail"])
            d["sampler_det"] = s
        self.assertIn("B01:selection_fail", failed(bug2)[0])

    def test_correlated_or_repeated_random_bits_are_caught(self):
        def bug(d):
            b = dict(d["sampler_bits"])
            b["B.5.5"] = list(b["B.1.1"])                  # two positions always equal
            d["sampler_bits"] = b
        self.assertIn("B03:z_pair", failed(bug)[0])

        def bug2(d):
            b = {k: list(v) for k, v in d["sampler_bits"].items()}
            for k in b:
                b[k][1::2] = b[k][0::2][:len(b[k][1::2])]  # every second sample repeats the previous
            d["sampler_bits"] = b
        f, _ = failed(bug2)
        self.assertIn("B03:no_repeated_samples", f)

    def test_biased_distribution_is_caught(self):
        def bug(d):
            d["sampler_dist"] = {"S.hist": [1500, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 500], "S.failures": 0}
        self.assertIn("B04:dist_chi_square", failed(bug)[0])

    # ---- training bugs ----
    @unittest.skipUnless((FIX / "scenarios.json").exists(), "fixtures not generated")
    def test_training_update_bugs_are_caught(self):
        name = "S1_init_L12"
        model = json.loads((FIX / "model_init.json").read_text())
        old1 = np.round(np.asarray(model["W1"]) / R.ULP) * R.ULP

        def wrong_sign(d):
            v = dict(d[name])
            new = np.asarray(v["T.L1.W_new"]).reshape(old1.shape)
            v["T.L1.W_new"] = 2 * old1 - new               # update applied with the wrong sign
            d[name] = v
        self.assertIn(f"C06:{name}:L1:W_update_vs_rounding_model", failed(wrong_sign)[0])

        def no_update(d):
            v = dict(d[name])
            v["T.L2.W_new"] = np.round(np.asarray(model["W2"]) / R.ULP) * R.ULP
            d[name] = v
        self.assertIn(f"C06:{name}:L2:W_update_vs_rounding_model", failed(no_update)[0])

        def biased(d):
            v = dict(d[name])
            new = np.asarray(v["T.L1.W_new"]).reshape(old1.shape)
            v["T.L1.W_new"] = old1 - 0.9 * (old1 - new)       # 10 % too small, e.g. a wrong lr constant
            d[name] = v
        f, _ = failed(biased)
        self.assertTrue({f"C06:{name}:L1:W_update_vs_rounding_model", f"C06:{name}:L1:W_rounding_noise_matches_model",
                         f"C06:{name}:L1:W_update_unbiased"} & f)

    @unittest.skipUnless((FIX / "scenarios.json").exists(), "fixtures not generated")
    def test_goodness_and_loss_errors_are_caught(self):
        name = "S1_init_L12"

        def bug(d):
            v = dict(d[name])
            g = list(v["T.L1.g"])
            g[3] += 0.01
            v["T.L1.g"] = g
            v["T.L2.loss"] = v["T.L2.loss"] + 0.01
            d[name] = v
        f, _ = failed(bug)
        self.assertIn(f"C03:{name}:L1:goodness", f)
        self.assertIn(f"C05:{name}:L2:loss", f)

    @unittest.skipUnless((FIX / "scenarios.json").exists(), "fixtures not generated")
    def test_production_training_disclosure_is_caught(self):
        def bug(d):
            v = dict(d["S8_init_L12_prod_fixed"])
            v["T.L1.g"] = [0.0] * 4
            d["S8_init_L12_prod_fixed"] = v
        self.assertIn("C09:S8_init_L12_prod_fixed:only_aggregates", failed(bug)[0])


if __name__ == "__main__":
    unittest.main()
