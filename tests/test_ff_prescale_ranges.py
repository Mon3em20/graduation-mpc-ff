"""Width-128 range assertions derived from the PLAINTEXT audit (scripts/ff_prescale_audit.py).

These tests do not run MPC and do not prove anything about MP-SPDZ; they check that
the measured plaintext ranges sit inside the sfix(16,31) / secure-primitive ranges that
were measured separately (docs/reports/secure_ff_prescaling.md)."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "mpc" / "ff" / "pre_scaling" / "SECURE-FF-PRESCALE-v1" / "audit" / "audit_summary.json"

SFIX_MAX = 2.0 ** 14          # sfix(16,31): k - f - 1 = 14 integer bits => |x| < 16384
ULP = 2.0 ** -16
EXP_SAFE_ABS_U = 24.0         # softplus/sigmoid grid validated to |u| = 24 (P02/P03)
RSQRT_VALIDATED_S = (2.0 ** -16, 16000.0)


@unittest.skipUnless(AUDIT.exists(), "run scripts/ff_prescale_audit.py first")
class RangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads(AUDIT.read_text())

    def records(self):
        for seed in self.audit["seeds"]:
            for stage, data in seed["stages"].items():
                for layer in data["layers"]:
                    for branch in ("pos", "neg"):
                        yield seed["seed"], stage, layer, branch, layer[branch]

    def test_audit_covers_multiple_seeds_and_stages(self):
        self.assertGreaterEqual(len(self.audit["seeds"]), 3)
        self.assertEqual(set(self.audit["seeds"][0]["stages"]), {"init", "after_layer1", "after_layer2"})
        self.assertEqual(self.audit["profile"]["architecture"], "784-128-128")
        self.assertEqual(self.audit["profile"]["threshold"], 2.0)

    def test_sfix_range_constant_is_2_pow_14(self):
        self.assertEqual(self.audit["sfix_limits"]["ulp"], ULP)
        # 2^15 in the audit file is the unsigned bound; the signed sfix(16,31) bound is 2^14
        self.assertEqual(SFIX_MAX, 16384.0)

    def test_goodness_far_below_sfix_overflow(self):
        worst = max(rec["goodness"]["max"] for _, _, _, _, rec in self.records())
        self.assertLess(worst, 20.0)                  # measured ~9.2 at init, ~3.5 after training
        self.assertLess(worst * 100, SFIX_MAX)        # >100x headroom

    def test_pre_relu_and_activation_ranges(self):
        for _, _, _, _, rec in self.records():
            self.assertLess(abs(rec["pre_relu"]["max"]), 4.0)
            self.assertLess(abs(rec["pre_relu"]["min"]), 4.0)
            self.assertLess(rec["post_relu"]["max"], 4.0)

    def test_softplus_inputs_inside_validated_range(self):
        for _, _, layer, _, _ in self.records():
            r = layer["softplus_input_range"]
            for key in ("u_pos_min", "u_pos_max", "u_neg_min", "u_neg_max"):
                self.assertLess(abs(r[key]), 8.0, key)      # |u| <= 7.2 measured; grid validated to 24
                self.assertLess(abs(r[key]), EXP_SAFE_ABS_U)

    def test_no_row_collapses_in_realistic_data(self):
        """Rows whose goodness rounds to zero although some activation is non-zero:
        the Tiny-v1 defect is not triggered by any measured MNIST row, but small
        ELEMENT activations are very common (so the row-level fix is still needed)."""
        for _, _, _, _, rec in self.records():
            self.assertEqual(rec["rows_nonzero_but_g_rounds_to_zero_ulp"], 0)
            self.assertEqual(rec["rows_all_zero"], 0)
            self.assertGreater(rec["goodness"]["min"], 0.1)
        elementwise = sum(rec["n_nonzero_below_2^-8"] for _, _, _, _, rec in self.records())
        self.assertGreater(elementwise, 1000)

    def test_rsqrt_operating_range_covers_measured_norms(self):
        for _, _, _, _, rec in self.records():
            self.assertGreater(rec["goodness"]["min"], RSQRT_VALIDATED_S[0])
            self.assertLess(rec["goodness"]["max"], RSQRT_VALIDATED_S[1])

    def test_gradient_and_weight_magnitudes(self):
        for seed in self.audit["seeds"]:
            for g in seed["gradients"]:
                self.assertLess(g["max_abs_dW"], 1.0)
                self.assertLess(g["max_abs_db"], 1.0)
                self.assertLess(g["max_abs_W"], 1.0)
                self.assertLess(g["max_abs_b"], 1.0)

    def test_score_ties_are_near_resolution(self):
        for seed in self.audit["seeds"]:
            self.assertGreater(seed["min_top2_gap"], 0.0)
            # a measurable fraction of validation images has a top-2 gap below 1e-3, comparable to
            # the fixed-point score error; argmax agreement is therefore statistical
            self.assertGreater(seed["top2_gap_fraction_below"]["0.001"], 0.0)


if __name__ == "__main__":
    unittest.main()
