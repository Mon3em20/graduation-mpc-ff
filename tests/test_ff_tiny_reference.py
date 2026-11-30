"""Tests for the independent Secure-FF-Tiny Python reference."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_tiny_reference as R  # noqa: E402

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None
try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = R.float_reference()
        cls.fx = R.FIXTURE

    def test_relu_negative_zero_positive_and_derivative_at_zero(self):
        out = R.relu([[-1.5, 0.0, 2.5]])
        self.assertEqual(out, [[0.0, 0.0, 2.5]])
        # PyTorch's relu gradient at exactly 0 is 0.
        self.assertEqual(R.relu_mask([[-1.5, 0.0, 2.5]]), [[0.0, 0.0, 1.0]])

    def test_softplus_and_sigmoid_are_stable_and_consistent(self):
        self.assertAlmostEqual(R.softplus(0.0), math.log(2.0), places=15)
        self.assertAlmostEqual(R.softplus(800.0), 800.0, places=9)   # no overflow
        self.assertAlmostEqual(R.softplus(-800.0), 0.0, places=12)
        for x in (-30.0, -2.0, 0.0, 1.5, 30.0):
            self.assertAlmostEqual(R.sigmoid(x) + R.sigmoid(-x), 1.0, places=14)
            # d softplus / dx == sigmoid
            h = 1e-6
            fd = (R.softplus(x + h) - R.softplus(x - h)) / (2 * h)
            self.assertAlmostEqual(fd, R.sigmoid(x), places=7)

    def test_fixture_exercises_required_cases(self):
        steps = [u for layer in self.ref["layers"] for u in layer["updates"]]
        first = self.ref["layers"][0]["updates"][0]
        z = first["z"]
        flat_z = [v for row in z for v in row]
        self.assertTrue(any(v > 0 for v in flat_z))
        self.assertTrue(any(v < 0 for v in flat_z))
        self.assertIn(0.0, flat_z, "layer-1 update 1 needs an exactly-zero pre-activation")
        for step in steps:
            self.assertNotEqual(step["g"][:2], step["g"][2:])
            self.assertTrue(any(abs(v) > 1e-2 for row in step["dW"] for v in row))
        for layer, (W, b) in enumerate(self.ref["final"]):
            initial = [(self.fx["W1"], self.fx["b1"]), (self.fx["W2"], self.fx["b2"])][layer]
            self.assertGreater(R.max_abs_diff(W, initial[0]), 1e-2)
        # all-zero activations exist -> normalisation edge exercised by components
        self.assertTrue(any(r == [0.0] * 3 for r in R.COMPONENT_FIXTURE["norm_in"]))

    def test_fixture_values_are_exact_in_sfix(self):
        for value in R.flatten([self.fx[k] for k in
                                ("W1", "b1", "W2", "b2", "x_pos", "x_neg")]):
            self.assertEqual(value * 2 ** 16, round(value * 2 ** 16))

    def test_goodness_uses_pre_normalisation_activations(self):
        h = [[3.0, 4.0]]
        self.assertEqual(R.goodness(h), [25.0])
        self.assertAlmostEqual(R.goodness(R.l2_normalize(h))[0], 1.0, places=12)

    def test_l2_normalisation_and_epsilon(self):
        out = R.l2_normalize([[3.0, 4.0], [0.0, 0.0], [1e-7, 0.0]])
        self.assertAlmostEqual(out[0][0], 0.6, places=12)
        self.assertEqual(out[1], [0.0, 0.0])             # zero row stays zero
        self.assertAlmostEqual(out[2][0], 0.1, places=12)  # eps clamp: 1e-7/1e-6

    def test_analytical_gradients_match_finite_differences(self):
        theta = self.fx["threshold"]
        for layer in range(2):
            x_pos = self.fx["x_pos"] if layer == 0 else self.ref["layers"][0]["norm_pos"]
            x_neg = self.fx["x_neg"] if layer == 0 else self.ref["layers"][0]["norm_neg"]
            W = [self.fx["W1"], self.fx["W2"]][layer]
            b = [self.fx["b1"], self.fx["b2"]][layer]
            for update in range(self.fx["updates_per_layer"]):
                step = R.layer_step(x_pos, x_neg, W, b, theta, self.fx["learning_rate"])
                fd_dW, fd_db = R.finite_difference_gradients(x_pos, x_neg, W, b, theta)
                # Layer-1 update 1 has a pre-activation exactly at the ReLU
                # kink (g = h^2 is C^1 but not C^2 there), so the central
                # difference carries an O(step) error (2e-8 at step 1e-6,
                # measured 2e-9 at 1e-7); elsewhere agreement is ~1e-10.
                self.assertLess(R.max_abs_diff(step["dW"], fd_dW), 1e-7)
                self.assertLess(R.max_abs_diff(step["db"], fd_db), 1e-7)
                W, b = step["W"], step["b"]

    def test_sgd_update_equals_w_minus_lr_grad(self):
        lr = self.fx["learning_rate"]
        step = R.layer_step(self.fx["x_pos"], self.fx["x_neg"], self.fx["W1"],
                            self.fx["b1"], self.fx["threshold"], lr)
        for i in range(2):
            for j in range(3):
                self.assertAlmostEqual(step["W"][i][j],
                                       self.fx["W1"][i][j] - lr * step["dW"][i][j], places=15)
        for j in range(3):
            self.assertAlmostEqual(step["b"][j], self.fx["b1"][j] - lr * step["db"][j], places=15)

    def test_loss_is_sum_of_batch_means(self):
        step = self.ref["layers"][0]["updates"][0]
        B = self.fx["batch_size"]
        self.assertAlmostEqual(step["loss"], sum(step["softplus"]) / B, places=14)

    def test_layerwise_training_freezes_previous_layer(self):
        last_l1 = self.ref["layers"][0]["updates"][-1]
        self.assertEqual(self.ref["final"][0][0], last_l1["W"])
        self.assertEqual(self.ref["final"][0][1], last_l1["b"])
        # layer-2 inputs are the L2-normalised outputs of the trained layer 1
        for row in self.ref["layers"][0]["norm_pos"] + self.ref["layers"][0]["norm_neg"]:
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in row)), 1.0, places=12)
        # Layer-1 training loss decreases; layer-2 as well.
        for layer in self.ref["layers"]:
            self.assertLess(layer["updates"][1]["loss"], layer["updates"][0]["loss"])

    def test_inference_prefers_positive_candidate(self):
        self.assertEqual(self.ref["inference"]["pos_wins"], [1, 1])

    def test_fixed_point_emulator_close_to_float(self):
        emu = R.fixed_reference()
        for l in range(2):
            self.assertLess(R.max_abs_diff(emu["final"][l][0], self.ref["final"][l][0]), 5e-4)
            self.assertLess(R.max_abs_diff(emu["final"][l][1], self.ref["final"][l][1]), 5e-4)
            self.assertLess(R.max_abs_diff(emu["layers"][l]["norm"],
                                           self.ref["layers"][l]["norm"]), 5e-4)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_config_matches_fixture(self):
        cfg = yaml.safe_load((ROOT / "configs" / "ff_tiny.yaml").read_text())
        for key in ("W1", "b1", "W2", "b2", "x_pos", "x_neg"):
            self.assertEqual(cfg["fixture"][key], self.fx[key])
        for key in ("architecture", "batch_size", "threshold", "learning_rate",
                    "updates_per_layer", "epsilon"):
            self.assertEqual(cfg[key], self.fx[key])
        self.assertEqual(cfg["mpc"]["commit"], "113c4e47dd94bca9ecab029d2f0abe649bea5c52")
        self.assertEqual(cfg["mpc"]["fixed_point"], "sfix(16,31)")

    @unittest.skipIf(torch is None, "torch not installed in this interpreter")
    def test_matches_pytorch_autograd_with_baseline_semantics(self):
        """Cross-check with the baseline's exact expressions (ff.py::train_layer_epoch)."""
        spec = importlib.util.spec_from_file_location(
            "ff_baseline_for_ref", ROOT / "src" / "baselines" / "ff.py")
        try:
            ff = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ff)
            normalized = ff.normalized
        except ImportError:
            normalized = lambda x: F.normalize(x, p=2, dim=1, eps=1e-6)  # noqa: E731
        theta = self.fx["threshold"]
        xs = [torch.tensor(self.fx["x_pos"], dtype=torch.float64),
              torch.tensor(self.fx["x_neg"], dtype=torch.float64)]
        params = [(self.fx["W1"], self.fx["b1"]), (self.fx["W2"], self.fx["b2"])]
        for layer, (W0, b0) in enumerate(params):
            W = torch.tensor(W0, dtype=torch.float64).T.clone().requires_grad_(True)  # [out,in]
            b = torch.tensor(b0, dtype=torch.float64).requires_grad_(True)
            pos, neg = xs
            gp = F.relu(pos @ W.T + b).square().sum(1)
            gn = F.relu(neg @ W.T + b).square().sum(1)
            loss = F.softplus(theta - gp).mean() + F.softplus(gn - theta).mean()
            loss.backward()
            step = self.ref["layers"][layer]["updates"][0]
            self.assertAlmostEqual(loss.item(), step["loss"], places=12)
            self.assertLess(R.max_abs_diff(W.grad.T.tolist(), step["dW"]), 1e-12)
            self.assertLess(R.max_abs_diff(b.grad.tolist(), step["db"]), 1e-12)
            # advance to the next layer with the reference's final layer-l params
            Wf, bf = self.ref["final"][layer]
            Wt = torch.tensor(Wf, dtype=torch.float64).T
            bt = torch.tensor(bf, dtype=torch.float64)
            xs = [normalized(F.relu(x @ Wt.T + bt)) for x in xs]
            self.assertLess(R.max_abs_diff(xs[0].tolist(),
                                           self.ref["layers"][layer]["norm_pos"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
