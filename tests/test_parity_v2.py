"""Static and plaintext tests for PARITY-v2 (no MPC compilation or execution)."""
import json
import math
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "mpc" / "programs" / "v2"
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
sys.path.insert(0, str(ROOT / "scripts"))


def shared_block(path):
    text = path.read_text()
    m = re.search(r"# ===== PARITY-v2 SHARED BEGIN =====\n(.*?)# ===== PARITY-v2 SHARED END =====", text, re.S)
    assert m, path
    return m.group(1)


def step_constants(step):     # executed copy of the shared helper (checked identical below)
    ns = {"math": math}
    exec(re.search(r"def step_constants.*?return k, q\n", shared_block(V2 / "ff_v2.mpc"), re.S).group(0), ns)
    return ns["step_constants"](step)


class SharedEngineering(unittest.TestCase):
    def test_shared_helpers_byte_identical(self):
        self.assertEqual(shared_block(V2 / "bp_v2.mpc"), shared_block(V2 / "ff_v2.mpc"))

    def test_step_constants_precision(self):
        for lr in (0.01, 0.015, 0.03, 0.05, 0.3, 0.005):
            for b in (8, 128):
                k, q = step_constants(lr / b)
                self.assertTrue(2 ** 13 <= k <= 2 ** 14)
                self.assertLess(abs(k / 2 ** q - lr / b) / (lr / b), 1e-4)

    def test_both_programs_use_fused_update_and_no_two_step_update(self):
        for name in ("bp_v2.mpc", "ff_v2.mpc"):
            text = (V2 / name).read_text()
            self.assertIn("fused_sgd(", text.split("PARITY-v2 SHARED END")[1])
            self.assertNotIn("* A_FIX) * S_FIX", text)
            self.assertNotIn("* LR) * inverse_batch", text)

    def test_no_per_row_dot_or_softmax_loops(self):
        ff = (V2 / "ff_v2.mpc").read_text()
        bp = (V2 / "bp_v2.mpc").read_text()
        self.assertNotRegex(ff, r"\.dot\(h\)|h1\.dot\(h1\)")
        self.assertNotIn("exp_for_softmax(logits)", bp)
        self.assertNotIn("ml.argmax(", bp)

    def test_same_compile_flags_in_runner(self):
        text = (ROOT / "scripts" / "run_v2.sh").read_text()
        self.assertIn('compile.py -M -E ring "$PROG"', text)
        self.assertNotIn(" -l ", text.split("COMPILE_CMD=")[1].split("\n")[0])

    def test_disclosure_prints_only_aggregates(self):
        for name, allowed in (("ff_v2.mpc", {"FFM.config", "FFM.train", "FFM.val", "FFM.best", "FFM.test",
                                             "FFM.failures", "FFM.done"}),
                              ("bp_v2.mpc", {"BPV2.config", "BPV2.train", "BPV2.val", "BPV2.best", "BPV2.test",
                                             "BPV2.done"})):
            tags = set(re.findall(r"print_ln\('([A-Z0-9]+\.\w+)", (V2 / name).read_text()))
            self.assertEqual(tags, allowed, name)

    def test_variant_switches(self):
        text = (V2 / "ff_v2.mpc").read_text()
        self.assertIn("LR = 0.01 if SYMBA else 0.03", text)
        self.assertIn("ALPHA = 4 ", text)
        self.assertIn("set(FEAT[1:]) <= {'C1', 'C2', 'C3'}", text)


class Runner(unittest.TestCase):
    def test_run_refused_without_confirmation(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("V2_CONFIRM")}
        r = subprocess.run(["bash", str(ROOT / "scripts" / "run_v2.sh"), "run", "ff_v2", "mini", "B", str(ROOT),
                            "/tmp/never-created-v2"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 3)
        self.assertFalse(Path("/tmp/never-created-v2").exists())

    def test_full_refused_without_owner_flag(self):
        env = dict({k: v for k, v in os.environ.items() if not k.startswith("V2_CONFIRM")}, V2_CONFIRM_RUN="yes")
        r = subprocess.run(["bash", str(ROOT / "scripts" / "run_v2.sh"), "run", "bp_v2", "full", "lr0.05", str(ROOT),
                            "/tmp/never-created-v2"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 3)

    def test_bad_arguments(self):
        for args in (["run", "ff_v2", "mini", "C1"], ["run", "bp_v2", "mini", "B"], ["compile", "xx", "mini", "B"]):
            r = subprocess.run(["bash", str(ROOT / "scripts" / "run_v2.sh"), *args, "x", "y"], capture_output=True)
            self.assertEqual(r.returncode, 2, args)


class References(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("numpy/torch not available")
        import ff_matched_reference as R
        cls.R = R
        try:
            cls.data = R.make_data("mini")
        except Exception as e:  # dataset missing
            raise unittest.SkipTest(f"MNIST not available: {e}")

    def test_ff_B_equals_v1_codesign_reference(self):
        import ff_codesign_reference as O
        import parity_v2_reference as P
        for kw in (dict(), dict(negatives="independent", rounding="stochastic", emulator_seed=5)):
            a = P.run_ff("B", 42, self.data, "mini", **kw)
            b = O.run_variant("B", 42, self.data, "mini", representation="folded", **kw)
            self.assertEqual([r["val_correct"] for r in a["history"]], [r["val_correct"] for r in b["history"]])
            for x, y in zip(a["history"], b["history"]):
                self.assertAlmostEqual(x["loss_weighted_sum"], y["loss_weighted_sum"], places=10)
            self.assertEqual(a["test_correct"], b["test_correct"])

    def test_symba_gradient_matches_finite_difference(self):
        import numpy as np
        import parity_v2_reference as P
        rng = np.random.default_rng(0)
        xp, xn = rng.random((4, 6)), rng.random((4, 6))
        W, b = rng.normal(size=(6, 3)) * 0.3, rng.normal(size=3) * 0.1
        _, _, _, dW, _ = P.symba_gradients(xp, xn, W, b)
        eps = 1e-6
        for i, j in ((0, 0), (2, 1), (5, 2)):
            Wp, Wm = W.copy(), W.copy()
            Wp[i, j] += eps
            Wm[i, j] -= eps
            num = (P.symba_gradients(xp, xn, Wp, b)[0] - P.symba_gradients(xp, xn, Wm, b)[0]) / (2 * eps)
            self.assertAlmostEqual(num, dW[i, j], places=6)

    def test_shared_image_layer1_is_exact(self):
        """C1 identity: add_label(x, y) @ W1 == X_img @ W1 + W1[y]."""
        import numpy as np
        rng = np.random.default_rng(1)
        x, y = rng.random((5, 784)), np.array([0, 3, 9, 3, 7])
        W = rng.normal(size=(784, 8))
        ximg = x.copy()
        ximg[:, :10] = 0
        np.testing.assert_allclose(self.R.add_label(x, y) @ W, ximg @ W + W[y], rtol=0, atol=1e-12)


class DepthControl(unittest.TestCase):
    """2026-12-08: one-hidden-layer BP control (bp_v2 lr*_h1)."""

    def test_program_depth_switch_is_guarded(self):
        text = (V2 / "bp_v2.mpc").read_text()
        self.assertIn("assert set(LR_PARTS[1:]) <= {'h1'}", text)
        self.assertIn("PARAMS = (W1, b1, W2, b2, W3, b3) if DEPTH == 2 else (W1, b1, W3, b3)", text)

    def test_runner_checks_bundle_depth(self):
        text = (ROOT / "scripts" / "run_v2.sh").read_text()
        self.assertIn('want = 1 if arg.endswith("_h1") else 2', text)

    def test_h1_bundle_parses_and_matches_plaintext_init(self):
        b = ROOT / "results/mpc/v2/bundles/bp_h1_seed42_mini"
        if not b.exists():
            raise unittest.SkipTest("h1 mini bundle not generated")
        try:
            import numpy as np
            import torch
            import torch.nn as nn
        except ImportError:
            raise unittest.SkipTest("numpy/torch not available")
        import parity_v2_reference as P
        meta, params, val, test, epochs = P.read_bp_bundle(b)       # asserts every token consumed
        self.assertEqual(meta["hidden_layers"], 1)
        self.assertEqual([p.shape for p in params], [(784, 128), (128,), (128, 10), (10,)])
        torch.manual_seed(42)                                        # bp_depth_control.py / bp.run init rule
        m = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
        np.testing.assert_allclose(params[0], m[1].weight.detach().numpy().T, atol=1e-6)
        np.testing.assert_allclose(params[2], m[3].weight.detach().numpy().T, atol=1e-6)


class BpBundle(unittest.TestCase):
    def test_mini_bundle_parses_in_program_order(self):
        b = ROOT / "results/mpc/v2/bundles/bp_seed42_mini"
        if not b.exists():
            raise unittest.SkipTest("mini bundle not generated")
        import parity_v2_reference as P
        meta, params, val, test, epochs = P.read_bp_bundle(b)       # asserts every token consumed
        self.assertEqual(len(epochs), meta["epochs"])
        self.assertEqual([int(r.argmax()) for r in val[1]], meta["labels"]["validation"])
        self.assertEqual([int(r.argmax()) for r in test[1]], meta["labels"]["test"])


if __name__ == "__main__":
    unittest.main()
