"""Tests of the plaintext co-design references (A, B) and of the program/config constants they mirror.  Plaintext only: nothing
here compiles, emulates or runs MP-SPDZ."""
import math
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np                          # noqa: E402
import ff_codesign_reference as C           # noqa: E402
import ff_matched_reference as R            # noqa: E402

PROG = ROOT / "mpc" / "programs" / "ff"
_DATA = {}


def mini():
    if "d" not in _DATA:
        _DATA["d"] = R.make_data("mini")
    return _DATA["d"]


def const(path, name):
    return float(re.search(rf"^{name} = ([0-9.]+)", (PROG / path).read_text(), re.M).group(1))


class Config(unittest.TestCase):
    def test_learning_rates_in_programs_match_variants(self):
        self.assertEqual((const("ff_matched.mpc", "LR"),), (0.01,))
        self.assertEqual((const("ff_codesign_base.mpc", "LR"), const("ff_codesign_base.mpc", "LR_L2")), (0.03, 0.03))
        self.assertEqual((const("ff_codesign_fixednorm.mpc", "LR"), const("ff_codesign_fixednorm.mpc", "LR_L2")), (0.03, 0.015))
        self.assertEqual(C.VARIANTS["A"]["lr"], 0.03)
        self.assertEqual(C.layer_lr("B", 1, "folded"), (0.03 * 0.5, 0.03))   # weights eta*c^2 (c^2 = 1/theta), bias eta
        self.assertEqual(C.layer_lr("B", 0, "folded"), (0.03, 0.03))
        self.assertEqual(C.layer_lr("B", 1, "original"), (0.03, 0.03))
        self.assertEqual(C.layer_lr("A", 1, "folded"), (0.03, 0.03))
        self.assertAlmostEqual(C.FIXED_SCALE ** 2, 1 / R.THETA)

    def test_update_constants_are_valid_for_both_batch_sizes(self):
        for lr in (0.03, 0.015):
            for b in (128, 8, 4):
                u = R.update_constants(lr, b)
                self.assertTrue(0.5 <= u["a"] < 1.0)
                self.assertGreaterEqual(u["scale_exact"], 2.0 ** -16)
                self.assertLess(abs(u["relative_error_vs_lr_over_batch"]), 2e-5)


class Numerics(unittest.TestCase):
    def test_positive_and_negative_construction(self):
        x = np.random.default_rng(0).random((5, 784))
        y = np.array([0, 3, 9, 3, 5])
        pos = R.add_label(x, y)
        self.assertTrue((pos[:, :10].sum(axis=1) == 1).all())
        self.assertTrue((pos[np.arange(5), y] == 1).all())
        np.testing.assert_array_equal(pos[:, 10:], x[:, 10:])
        for off in range(1, 10):
            neg = R.add_label(x, (y + off) % 10)
            self.assertTrue((neg[:, :10].argmax(axis=1) != y).all())      # never the true label

    def test_negative_offset_stream_is_uniform_incorrect(self):
        offs = R.baseline_negative_offsets(42, [128] * 40, 1)[0]
        flat = [o for b in offs for o in b]
        self.assertTrue(min(flat) >= 1 and max(flat) <= 9)
        for k in range(1, 10):
            self.assertTrue(abs(flat.count(k) / len(flat) - 1 / 9) < 0.02)

    def test_normalisations(self):
        h = np.abs(np.random.default_rng(1).standard_normal((6, 128)))
        a = C.between_layers(h, "l2", "original")
        np.testing.assert_allclose((a * a).sum(axis=1), 1.0, atol=1e-12)           # A: unit norm
        b = C.between_layers(h, "fixed", "original")
        np.testing.assert_allclose(b, h / math.sqrt(2.0))                            # B: public scale
        np.testing.assert_allclose((b * b).sum(axis=1), (h * h).sum(axis=1) / 2.0)   # ||c h||^2 = g / theta
        np.testing.assert_array_equal(C.between_layers(h, "fixed", "folded"), h)     # scale lives in W2'

    def test_goodness_is_pre_normalisation_squared_relu_sum(self):
        rng = np.random.default_rng(2)
        x, W, b = rng.random((4, 8)), rng.standard_normal((8, 5)), rng.standard_normal(5)
        _, h = R.forward_layer(x, W, b)
        self.assertTrue((h >= 0).all())
        loss, gp, gn, dW, db = R.layer_gradients(x, x, W, b)
        np.testing.assert_allclose(gp, (h * h).sum(axis=1))

    def test_manual_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(3)
        xp, xn, W, b = rng.random((4, 8)), rng.random((4, 8)), rng.standard_normal((8, 5)) * .5, rng.standard_normal(5) * .5
        _, _, _, dW, db = R.layer_gradients(xp, xn, W, b)
        eps = 1e-6
        for (i, j) in ((0, 0), (3, 2), (7, 4)):
            Wp = W.copy(); Wp[i, j] += eps
            Wm = W.copy(); Wm[i, j] -= eps
            fd = (R.layer_gradients(xp, xn, Wp, b)[0] - R.layer_gradients(xp, xn, Wm, b)[0]) / (2 * eps)
            self.assertAlmostEqual(fd, dW[i, j], places=6)


class VariantRuns(unittest.TestCase):
    def test_M0_reproduces_the_validated_reference_exactly(self):
        d = mini()
        a = C.run_variant("M0", 42, d, "mini")
        b = R.run_reference(42, d, "mini", "baseline", "float")
        for ra, rb in zip(a["history"], b["history"]):
            self.assertEqual(ra["loss_weighted_sum"], rb["loss_weighted_sum"])
            self.assertEqual(ra["val_correct"], rb["val_correct"])
        self.assertEqual((a["best_epoch"], a["test_correct"]), (b["best_epoch"], b["test_correct"]))

    def test_A_differs_from_M0_only_by_learning_rate(self):
        d = mini()
        a = C.run_variant("A", 42, d, "mini")
        b = R.run_reference(42, d, "mini", "baseline", "float", lr=0.03)
        for ra, rb in zip(a["history"], b["history"]):
            self.assertEqual(ra["loss_weighted_sum"], rb["loss_weighted_sum"])

    def test_B_folded_and_original_parametrisations_are_equivalent(self):
        d = mini()
        o = C.run_variant("B", 42, d, "mini", representation="original")
        f = C.run_variant("B", 42, d, "mini", representation="folded")
        for ro, rf in zip(o["history"], f["history"]):
            self.assertAlmostEqual(ro["loss_weighted_sum"], rf["loss_weighted_sum"], places=3)  # c_enc vs exact c only
            self.assertEqual(ro["val_correct"], rf["val_correct"])
        self.assertEqual((o["best_epoch"], o["test_correct"]), (f["best_epoch"], f["test_correct"]))
        # layer 2: W2' == c * W2 after training, bias identical
        W2o, b2o = o["final_params"][1]
        W2f, b2f = f["final_params"][1]
        np.testing.assert_allclose(W2f, C.FIXED_SCALE * W2o, atol=1e-4)
        np.testing.assert_allclose(b2f, b2o, atol=1e-4)
        np.testing.assert_allclose(f["final_params"][0][0], o["final_params"][0][0], atol=1e-12)   # layer 1 unchanged

    def test_layer_one_identical_in_A_and_B_and_B_layer2_differs(self):
        d = mini()
        a, b = C.run_variant("A", 42, d, "mini"), C.run_variant("B", 42, d, "mini")
        l1 = [r for r in a["history"] if r["layer"] == 1]
        l1b = [r for r in b["history"] if r["layer"] == 1]
        for ra, rb in zip(l1, l1b):
            self.assertEqual(ra["loss_weighted_sum"], rb["loss_weighted_sum"])
        self.assertNotEqual(a["history"][-1]["loss_weighted_sum"], b["history"][-1]["loss_weighted_sum"])

    def test_checkpoint_rule_is_strict_improvement_first_epoch_always(self):
        for v in ("A", "B"):
            r = C.run_variant(v, 42, mini(), "mini")
            vals = [h["val_correct"] for h in r["history"] if h["val_correct"] is not None]
            best, ep = -1, 0
            for i, x in enumerate(vals, 1):
                if x > best:
                    best, ep = x, i
            self.assertEqual((r["best_epoch"], r["best_val_correct"]), (ep, best))

    def test_stochastic_emulator_is_close_to_float(self):
        d = mini()
        f = C.run_variant("B", 42, d, "mini", rounding="float", representation="folded")
        s = C.run_variant("B", 42, d, "mini", negatives="baseline", rounding="stochastic", representation="folded", emulator_seed=1)
        for rf, rs in zip(f["history"], s["history"]):
            self.assertLess(abs(rf["loss_weighted_sum"] - rs["loss_weighted_sum"]) / rf["loss_weighted_sum"], 5e-3)

    def test_predictions_are_first_index_on_ties(self):
        s = np.zeros((3, 10)); s[1, [2, 7]] = 5.0
        self.assertEqual(int(np.argmax(s[1])), 2)


if __name__ == "__main__":
    unittest.main()
