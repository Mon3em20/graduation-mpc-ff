"""Tests for scripts/verify/verify_ff_tiny.py using synthetic MPC-style logs.

The synthetic logs are the float reference rounded to sfix(16,31) (as the
emulator does), so they stand in for a correct MPC run.  Mutated logs model
plausible implementation bugs and MUST be rejected."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
import ff_tiny_reference as R  # noqa: E402
import verify_ff_tiny as V  # noqa: E402


def fmt(value):
    if isinstance(value, list):
        return "[" + ", ".join(fmt(v) for v in value) + "]"
    return repr(round(float(value), 7))


def make_logs(mutate=None):
    ref = R.float_reference()
    t, c = {}, {}
    cf = R.COMPONENT_FIXTURE
    c["C.relu_out"] = [max(v, 0.0) for v in cf["relu_in"]]
    c["C.relu_mask"] = [1.0 if v > 0 else 0.0 for v in cf["relu_in"]]
    c["C.softplus"] = [R.softplus(v) for v in cf["softplus_in"]]
    c["C.sigmoid"] = [R.sigmoid(v) for v in cf["softplus_in"]]
    c["C.goodness"] = R.goodness(cf["norm_in"])
    c["C.norm_out"] = R.l2_normalize(cf["norm_in"])
    for l in (1, 2):
        layer = ref["layers"][l - 1]
        for u in (1, 2):
            s = layer["updates"][u - 1]
            tag = f"L{l}U{u}"
            for key in ("z", "h", "g", "u", "softplus", "dz", "dW", "db"):
                t[f"{tag}.{key}"] = s[key]
            t[f"{tag}.mask"] = [[1.0 if v > 0 else 0.0 for v in row] for row in s["z"]]
            t[f"{tag}.sigmoid"] = s["sigmoid"]
            t[f"{tag}.loss"] = s["loss"]
            t[f"{tag}.W_new"], t[f"{tag}.b_new"] = s["W"], s["b"]
        t[f"L{l}.final_h"], t[f"L{l}.final_g"] = layer["final_h"], layer["final_g"]
        t[f"L{l}.norm"] = layer["norm"]
        t[f"L{l}.W_final"], t[f"L{l}.b_final"] = ref["final"][l - 1]
    t["INF.score"] = ref["inference"]["score_pos"] + ref["inference"]["score_neg"]
    t["INF.pos_wins"] = ref["inference"]["pos_wins"]
    t["AGG.layer1_loss"] = ref["layers"][0]["updates"][-1]["loss"]
    t["AGG.layer2_loss"] = ref["layers"][1]["updates"][-1]["loss"]
    t["AGG.pos_wins"] = sum(ref["inference"]["pos_wins"])
    if mutate:
        mutate(t, c)
    return t, c


def write(directory, name, values):
    path = Path(directory) / name
    path.write_text("\n".join(f"{k}={fmt(v)}" for k, v in values.items()) + "\n")
    return path


class VerificationTests(unittest.TestCase):
    def run_verifier(self, mutate=None, prod=True):
        with tempfile.TemporaryDirectory() as d:
            t, c = make_logs(mutate)
            train = write(d, "train.log", t)
            comp = write(d, "comp.log", c)
            prod_log = write(d, "prod.log", {k: v for k, v in t.items()
                                             if k.startswith("AGG.")}) if prod else None
            return V.verify(train, comp, prod_log)

    def failed(self, mutate):
        return {r["test_id"] for r in self.run_verifier(mutate).rows if not r["passed"]}

    def test_correct_logs_pass_every_test(self):
        rep = self.run_verifier()
        self.assertEqual([r["test_id"] for r in rep.rows if not r["passed"]], [])
        self.assertGreaterEqual(len(rep.rows), 60)

    def test_every_row_records_required_fields(self):
        for row in self.run_verifier().rows:
            for key in ("test_id", "fixture", "expected", "actual", "max_abs_error",
                        "max_rel_error", "evidence", "passed"):
                self.assertIn(key, row)

    def test_relu_derivative_at_zero_bug_is_caught(self):
        def bug(t, c):  # derivative 1 at z == 0 (e.g. ml.relu_prime style)
            c["C.relu_mask"][2] = 1.0
        self.assertIn("T01:relu_mask", self.failed(bug))

    def test_missing_factor_two_in_gradient_is_caught(self):
        def bug(t, c):
            for tag in ("L1U1", "L1U2", "L2U1", "L2U2"):
                t[f"{tag}.dW"] = [[v / 2 for v in row] for row in t[f"{tag}.dW"]]
        failed = self.failed(bug)
        self.assertIn("T08:L1U1:dW_db", failed)
        self.assertIn("T08:L1U1:fd", failed)

    def test_wrong_sgd_sign_is_caught(self):
        def bug(t, c):
            ref = R.float_reference()["layers"][0]["updates"][0]
            t["L1U1.W_new"] = [[2 * w0 - w1 for w0, w1 in zip(r0, r1)] for r0, r1 in
                               zip(R.FIXTURE["W1"], ref["W"])]
        self.assertIn("T09:L1U1", self.failed(bug))

    def test_normalising_before_goodness_is_caught(self):
        def bug(t, c):
            t["L1U1.g"] = [1.0] * 4          # goodness of already-normalised rows
        self.assertIn("T02:L1U1", self.failed(bug))

    def test_state_not_persisted_is_caught(self):
        def bug(t, c):
            t["L1.W_final"] = R.FIXTURE["W1"]    # update lost
        self.assertIn("T14:L1W_final", self.failed(bug))

    def test_unnormalised_zero_row_is_caught(self):
        def bug(t, c):
            c["C.norm_out"][0] = [1.0, 0.0, 0.0]
        self.assertIn("T11:l2_zero_row", self.failed(bug))

    def test_nan_or_overflow_is_caught(self):
        def bug(t, c):
            t["L1U1.loss"] = 1e9
        self.assertIn("T15:stability", self.failed(bug))

    def test_prod_mode_extra_disclosure_is_caught(self):
        with tempfile.TemporaryDirectory() as d:
            t, c = make_logs()
            prod = dict(t)                               # leaks everything
            rep = V.verify(write(d, "t.log", t), write(d, "c.log", c),
                           write(d, "p.log", prod))
            failed = {r["test_id"] for r in rep.rows if not r["passed"]}
            self.assertIn("T17:prod_disclosure", failed)

    def test_within_calibrated_noise_still_passes(self):
        def noise(t, c):   # 3 ulp perturbation of the first update's weights
            t["L1U1.W_new"] = [[v + 3 * R.ULP for v in row] for row in t["L1U1.W_new"]]
        self.assertNotIn("T09:L1U1", self.failed(noise))

    def test_tolerances_are_small_relative_to_updates(self):
        # Largest tolerance (26 ulp = 4e-4) is far below the 5e-2 scale of an SGD step.
        self.assertLess(max(V.TOLERANCE_ULPS.values()) * R.ULP, 5e-4)

    def test_parse_log_reads_mpspdz_formatting(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.log"
            p.write_text("L1U1.z=[[1.75, 0.25], [1, 0]]\nTime = 0.05 seconds\n"
                         "AGG.pos_wins=2\nrandom line\n")
            values, warnings = V.parse_log(p)
            self.assertEqual(values["L1U1.z"], [[1.75, 0.25], [1, 0]])
            self.assertEqual(values["AGG.pos_wins"], 2)
            self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
