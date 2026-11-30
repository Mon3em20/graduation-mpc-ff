"""Text-level checks of the derived co-design Secure-FF programs (never compiles or runs MP-SPDZ)."""
import hashlib, re, subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FF = ROOT / "mpc" / "programs" / "ff"
MATCHED_SHA = "d087d4ac79510f41daba559c847a518e9dec55530d2160c090e8b9a229e368b4"


class DerivedPrograms(unittest.TestCase):
    def test_original_program_untouched(self):
        self.assertEqual(hashlib.sha256((FF / "ff_matched.mpc").read_bytes()).hexdigest(), MATCHED_SHA)

    def test_generated_files_current(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_ff_codesign_programs.py"), "--lr", "0.03", "--check"])
        self.assertEqual(r.returncode, 0, "run scripts/build_ff_codesign_programs.py --lr 0.03")

    def test_fixednorm_has_no_secret_normalisation_calls(self):
        t = (FF / "ff_codesign_fixednorm.mpc").read_text()
        self.assertEqual(len(re.findall(r"=\s*l2_normalize_rows_v1\(", t)), 0)       # definition kept, never called
        self.assertIn("X2 = H1", t)
        self.assertIn("N1 = H1", t)
        self.assertIn("W2.assign_vector(W2.get_vector() * cfix(FIXED_SCALE))", t)

    def test_base_keeps_normalisation_and_only_changes_step_size(self):
        base = (FF / "ff_codesign_base.mpc").read_text()
        self.assertEqual(len(re.findall(r"=\s*l2_normalize_rows_v1\(", base)), 2)
        self.assertIn("LR = 0.03", base)

    def test_bias_step_unscaled_and_weight_step_scaled_by_c_squared(self):
        t = (FF / "ff_codesign_fixednorm.mpc").read_text()
        self.assertIn("LR_L2 = 0.015", t)            # lr * c^2 with c^2 = 1/theta = 0.5
        self.assertIn("(db * A_FIX_B) * S_FIX_B", t)
        self.assertIn("(dW * A_FIX) * S_FIX", t)

    def test_step_constants_in_range_for_both_batch_sizes(self):
        import math
        for lr in (0.03, 0.015):
            for b in (128, 8):
                s = math.floor(math.log(1.0 / (lr / b), 2))
                a = (lr / b) * 2 ** s
                self.assertTrue(0.5 <= a < 1.0 and 2 ** -s >= 2.0 ** -16, (lr, b))

    def test_no_new_opened_values_and_no_private_inputs_changed(self):
        orig, new = (FF / "ff_matched.mpc").read_text(), (FF / "ff_codesign_fixednorm.mpc").read_text()
        self.assertEqual(orig.count(".reveal()"), new.count(".reveal()"))
        self.assertEqual(orig.count("input_from"), new.count("input_from"))
        for forbidden in ("use_trunc_pr", "round_nearest", "use_edabit", "use_split"):
            self.assertNotIn(forbidden, new)


if __name__ == "__main__":
    unittest.main()
