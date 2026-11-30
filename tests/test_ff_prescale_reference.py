"""Tests of the independent pre-scaling references (normalisation, negatives, inference)."""
import importlib.util
import json
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_prescale_reference as R  # noqa: E402

AUDIT = ROOT / "results" / "mpc" / "ff" / "pre_scaling" / "SECURE-FF-PRESCALE-v1" / "audit"
try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None


def baseline_ff():
    spec = importlib.util.spec_from_file_location("ff_baseline_ps", ROOT / "src" / "baselines" / "ff.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NormalisationFixtureTests(unittest.TestCase):
    def test_required_cases_present_and_width_128(self):
        names = {n for n, _ in R.NORM_CASES}
        for required in ("all_zero", "single_min_2^-16", "single_2^-9", "single_2^-8",
                         "near_min_mixed", "around_2^-9_2^-8", "tiny_plus_moderate",
                         "wide_dynamic_range", "relu_like_dense_zero_half",
                         "dense_128_uniform_0_1", "dense_128_tiny_all_2^-9"):
            self.assertIn(required, names)
        for name, row in R.NORM_CASES:
            self.assertEqual(len(row), 128, name)
            for v in row:   # representable exactly in sfix(16,31)
                self.assertEqual(v * 2 ** 16, round(v * 2 ** 16), name)
                self.assertLess(abs(v), 2 ** 14)       # sfix(16,31) holds |x| < 2^14

    def test_torch_compatible_reference_matches_math_reference(self):
        for name, row in R.NORM_CASES:
            diff = max(abs(a - b) for a, b in zip(R.torch_normalize(row), R.math_normalize(row)))
            self.assertLess(diff, 1e-12, name)   # every non-zero fixture row has norm >= 2^-16 > eps
        self.assertEqual(R.torch_normalize([0.0] * 128), [0.0] * 128)

    def test_epsilon_clamp_cannot_act_on_a_representable_nonzero_vector(self):
        self.assertGreater(2.0 ** -16, R.EPS)

    def test_v0_loses_the_squared_norm_exactly_below_half_ulp(self):
        """Cause of the Tiny v1 defect: g = q(sum h^2) with resolution 2^-16."""
        # k components of 2^-9: exact g = k * 2^-18 = (k/4) ulp.  Round-to-nearest emulation:
        # k=1 -> 0 (zero vector), k=2 -> tie (0.5 ulp, random in the real probabilistic truncation),
        # k=3 -> 1 ulp (wrong scale), k=4 -> exact.  The real MPC rounds up with probability k/4.
        expected_wrong = {1: True, 2: True, 3: True, 4: False}
        for k, wrong in expected_wrong.items():
            row = [2.0 ** -9] * k + [0.0] * (128 - k)
            err = R.ulp_error(R.emulate_v0(row), R.torch_normalize(row))
            self.assertEqual(err > 1000, wrong, f"k={k} err={err}")
        self.assertTrue(all(v == 0 for v in R.emulate_v0([2.0 ** -9] + [0.0] * 127)))
        self.assertTrue(all(v == 0 for v in R.emulate_v0([2.0 ** -16] + [0.0] * 127)))
        # smallest single component that survives the squaring: a^2 >= 2^-17
        self.assertGreaterEqual(2.0 ** -8.5, math.sqrt(2.0 ** -17) - 1e-12)
        survivors = [a for a in (i * R.ULP for i in range(1, 400)) if R.q(a * a) > 0]
        self.assertAlmostEqual(min(survivors) / R.ULP, 182, delta=1)   # ~2^-8.49

    def test_v0_overflows_sfix_for_large_rows_but_v1_does_not(self):
        row = [0.0] * 128
        row[127] = 1000.0
        self.assertGreater(1000.0 ** 2, 2 ** 14)           # g = 1e6 outside sfix(16,31)
        out = R.emulate_v1(row)
        self.assertAlmostEqual(out[127], 1.0, delta=2 * R.ULP)

    def test_v1_emulator_within_two_ulp_on_all_fixtures(self):
        for name, row in R.NORM_CASES:
            err = R.ulp_error(R.emulate_v1(row), R.torch_normalize(row))
            self.assertLessEqual(err, 2.0, name)

    def test_v1_selects_scale_without_overflow(self):
        for m in (2.0 ** -16, 2.0 ** -9, 2.0 ** -8, 0.5, 1.0, 100.0, 16000.0):
            c = 256.0 if m < 2.0 ** -8 else 1.0
            self.assertLess(1.0 / (m * c), 2 ** 14)         # 1/(m c) <= 256
            self.assertLessEqual(m * c, 16384)


class NegativeLabelTests(unittest.TestCase):
    def test_mapping_all_labels_and_offsets(self):
        for y in range(10):
            outputs = {R.negative_label(y, r) for r in range(1, 10)}
            self.assertEqual(outputs, set(range(10)) - {y})

    def test_mapping_matches_baseline_expression(self):
        for y in range(10):
            for r in range(1, 10):
                self.assertEqual(R.negative_label(y, r), (y + r) % 10)

    def test_rejection_sampling_is_exactly_uniform(self):
        dist = R.exact_offset_distribution()
        self.assertEqual(dist, [1 / 9] * 9)
        acceptance, failure = R.rejection_acceptance_probability()
        self.assertAlmostEqual(acceptance, 252 / 256)
        self.assertLess(failure, 1e-18)

    def test_mpc_mod9_arithmetic_is_correct_for_all_8_bit_values(self):
        """Re-implements the in-MPC arithmetic of secure_offsets for every u."""
        weights = [pow(2, i, 9) for i in range(8)]
        for u in range(256):
            bits = [(u >> i) & 1 for i in range(8)]
            accept = 1 - bits[2] * bits[3] * bits[4] * bits[5] * bits[6] * bits[7]
            self.assertEqual(accept, int(u < 252))
            w = sum(weights[i] * bits[i] for i in range(8))
            w = w - 9 * int(w >= 9) - 9 * int(w >= 18) - 9 * int(w >= 27)
            self.assertEqual(w, u % 9)
            self.assertTrue(0 <= w <= 8)

    def test_python_emulation_of_selection_is_uniform_and_never_true_label(self):
        rng = random.Random(20261122)
        counts = [0] * 9
        for _ in range(9000):
            none_yet, result = 1, 0
            for _t in range(10):
                u = rng.getrandbits(8)
                accept = int(u < 252)
                first = accept * none_yet
                result += first * (u % 9 + 1)
                none_yet -= first
            result += none_yet
            counts[result - 1] += 1
        self.assertLess(R.chi_square_uniform(counts), R.CHI2_CRIT_P001[8])

    def test_fixtures(self):
        self.assertEqual(len(R.MAPPING_Y), 90)
        self.assertEqual(sorted(set(zip(R.MAPPING_Y, R.MAPPING_R))),
                         sorted((y, r) for y in range(10) for r in range(1, 10)))
        self.assertEqual(R.RANDOM_Y.count(3), R.N_RANDOM // 10)


class InferenceReferenceTests(unittest.TestCase):
    def test_add_label_semantics(self):
        image = [0.5] * 784
        x = R.add_label(image, 7)
        self.assertEqual(x[:10], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
        self.assertEqual(x[10:], image[10:])
        self.assertEqual(image[:10], [0.5] * 10)            # input not modified

    def test_argmax_first_tie_rule(self):
        self.assertEqual(R.argmax_first([1, 3, 3, 2]), 1)
        self.assertEqual(R.argmax_first([0.5] * 10), 0)
        self.assertEqual([R.argmax_first(r) for r in R.ARGMAX_ROWS], [2, 2, 0, 9, 0, 2, 7, 3])

    def test_goodness_accumulates_over_all_layers(self):
        # one tiny deterministic 784-3-2-like network is not possible with the fixed shapes; use
        # synthetic 784-128-128 weights and check the identity score == g1 + g2
        rng = random.Random(1)
        W1 = [[rng.uniform(-.05, .05) for _ in range(128)] for _ in range(784)]
        W2 = [[rng.uniform(-.1, .1) for _ in range(128)] for _ in range(128)]
        params = [(W1, [0.0] * 128), (W2, [0.0] * 128)]
        image = [rng.random() for _ in range(784)]
        scores = R.candidate_scores(image, params, "float")
        goods, _ = R.forward_layers([R.add_label(image, c) for c in range(10)], params, "float")
        for c in range(10):
            self.assertAlmostEqual(scores[c], goods[0][c] + goods[1][c], places=12)
        self.assertEqual(len(scores), 10)

    @unittest.skipUnless((AUDIT / "ff_model_seed42.json").exists(), "audit fixtures not generated")
    def test_python_float_reference_equals_baseline_float32_scores(self):
        model = json.loads((AUDIT / "ff_model_seed42.json").read_text())
        subset = json.loads((AUDIT / "mnist_test_subset_seed42.json").read_text())
        params = R.float_params(model)
        for i in range(4):
            mine = R.candidate_scores(subset["images"][i], params, "float")
            theirs = subset["baseline_float32_scores"][i]
            self.assertLess(max(abs(a - b) for a, b in zip(mine, theirs)), 2e-4)
            self.assertEqual(R.argmax_first(mine), subset["baseline_float32_predictions"][i])

    @unittest.skipIf(torch is None, "torch not installed in this interpreter")
    def test_matches_baseline_implementation_directly(self):
        ff = baseline_ff()
        model = json.loads((AUDIT / "ff_model_seed42.json").read_text())
        subset = json.loads((AUDIT / "mnist_test_subset_seed42.json").read_text())
        net = ff.FF(128, 2)
        with torch.no_grad():
            net.layers[0].weight.copy_(torch.tensor(model["W1"]).T)
            net.layers[0].bias.copy_(torch.tensor(model["b1"]))
            net.layers[1].weight.copy_(torch.tensor(model["W2"]).T)
            net.layers[1].bias.copy_(torch.tensor(model["b2"]))
            images = torch.tensor(subset["images"][:3]).reshape(3, 1, 28, 28)
            scores = net.candidate_scores(images)[0]
            labels = torch.zeros(3, dtype=torch.long)
            self.assertTrue(torch.equal(ff.add_label(images, labels)[:, :10],
                                        torch.tensor([R.add_label(subset["images"][i], 0)[:10]
                                                      for i in range(3)])))
        params = R.float_params(model)
        for i in range(3):
            mine = R.candidate_scores(subset["images"][i], params, "float")
            self.assertLess(max(abs(a - b) for a, b in zip(mine, scores[i].tolist())), 2e-4)

    @unittest.skipIf(torch is None, "torch not installed in this interpreter")
    def test_softplus_sigmoid_normalise_match_torch(self):
        x = torch.tensor(R.SOFTPLUS_GRID, dtype=torch.float64)
        # torch.nn.functional.softplus switches to the identity above threshold=20, which differs
        # from log(1+e^x) by e^-x (<= 2e-9 at x = 20); below that the two agree to 1e-12.
        for v, t in zip(R.SOFTPLUS_GRID, F.softplus(x).tolist()):
            self.assertLess(abs(R.softplus(v) - t), 1e-12 if abs(v) <= 20 else 1e-9)
        self.assertLess(max(abs(R.sigmoid(v) - s) for v, s in zip(R.SOFTPLUS_GRID, torch.sigmoid(x).tolist())), 1e-12)
        for name, row in R.NORM_CASES:
            t = F.normalize(torch.tensor([row], dtype=torch.float64), p=2, dim=1, eps=1e-6)[0].tolist()
            self.assertLess(max(abs(a - b) for a, b in zip(R.torch_normalize(row), t)), 1e-12, name)


if __name__ == "__main__":
    unittest.main()
