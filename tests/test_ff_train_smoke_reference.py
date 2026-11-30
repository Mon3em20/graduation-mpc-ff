"""Tests of the independent references for SECURE-FF-TRAIN-SMOKE-v1 (sampler, embedding, training step)."""
import importlib.util
import json
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "reference"))
import ff_train_smoke_reference as R  # noqa: E402

FIX = ROOT / "results" / "mpc" / "ff" / "training_smoke" / "SECURE-FF-TRAIN-SMOKE-v1" / "fixtures"
try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None
try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None


class SamplerReferenceTests(unittest.TestCase):
    def test_mpc_arithmetic_matches_plaintext_definition_for_every_byte(self):
        for u in range(256):
            accept, r = R.candidate_in_mpc_arithmetic(R.bits_of(u))
            self.assertEqual(accept, int(u < 252), u)
            if u < 252:
                self.assertEqual(r, 1 + u % 9, u)
            self.assertTrue(1 <= r <= 9 or accept == 0)

    def test_252_is_a_multiple_of_9_so_accepted_values_are_uniform(self):
        self.assertEqual(252 % 9, 0)
        counts = [0] * 9
        for u in range(252):
            counts[u % 9] += 1
        self.assertEqual(set(counts), {28})

    def test_selection_semantics(self):
        self.assertEqual(R.select_reference([5] + [0] * 9), (6, 0, 0))
        self.assertEqual(R.select_reference([252, 253, 17] + [1] * 7), (1 + 17 % 9, 0, 2))
        self.assertEqual(R.select_reference([255] * 10), (1, 1, None))
        self.assertEqual(R.select_reference([252] * 9 + [251]), (1 + 251 % 9, 0, 9))

    def test_deterministic_cases_cover_every_branch(self):
        cases = R.det_cases()
        first = [R.select_reference(c)[2] for c in cases]
        self.assertEqual(set(range(10)) | {None}, set(first))
        self.assertEqual({c[0] for c in cases[:256]}, set(range(256)))
        lines = R.det_input_lines(cases)
        self.assertEqual(len(lines), 80)
        self.assertTrue(all(len(l) == len(cases) for l in lines))

    def test_exact_output_distribution_and_fallback_bias(self):
        probs, p_fail = R.exact_offset_probabilities()
        self.assertEqual(sum(probs.values()), 1)
        self.assertEqual(p_fail, Fraction(4, 256) ** 10)
        self.assertLess(float(p_fail), 1e-18)
        spread = max(probs.values()) - min(probs.values())
        self.assertEqual(spread, p_fail)                       # only offset 1 is affected
        total_variation = Fraction(1, 2) * sum(abs(p - Fraction(1, 9)) for p in probs.values())
        self.assertLess(float(total_variation), 8e-19)         # 7.7e-19: negligible, documented

    def test_python_replica_of_the_mpc_selection_is_uniform(self):
        rng = random.Random(99)
        counts = [0] * 9
        for _ in range(9000):
            us = [rng.getrandbits(8) for _ in range(10)]
            r, fail, _ = R.select_reference(us)
            counts[r - 1] += 1
        self.assertLess(R.chi_square_uniform_counts(counts), 26.124)


class BitStatisticsTests(unittest.TestCase):
    def rows(self, n=1500, seed=3):
        rng = random.Random(seed)
        return [[rng.getrandbits(1) for _ in range(80)] for _ in range(n)]

    def test_fair_independent_bits_pass(self):
        st = R.bit_statistics(self.rows())
        self.assertLess(st["z_bias"], st["critical_z"])
        self.assertLess(st["z_pair"], st["critical_z"])
        self.assertLess(st["z_serial"], st["critical_z"])
        self.assertEqual(st["duplicates"], 0)

    def test_detects_correlated_positions(self):
        rows = self.rows()
        for r in rows:
            r[41] = r[3]                       # two positions that are always equal
        self.assertGreater(R.bit_statistics(rows)["z_pair"], R.bit_statistics(rows)["critical_z"])

    def test_detects_bias_serial_correlation_and_reuse(self):
        rng = random.Random(5)
        biased = [[int(rng.random() < 0.6) for _ in range(80)] for _ in range(1500)]
        self.assertGreater(R.bit_statistics(biased)["z_bias"], R.bit_statistics(biased)["critical_z"])
        rows = self.rows()
        for i in range(1, len(rows), 2):
            rows[i] = list(rows[i - 1])        # every second sample reuses the previous bits
        st = R.bit_statistics(rows)
        self.assertGreater(st["duplicates"], 0)
        self.assertGreater(st["z_serial"], st["critical_z"])


class EmbeddingReferenceTests(unittest.TestCase):
    def test_all_90_combinations(self):
        seen = set()
        for i, (y, r) in enumerate(zip(R.EMBED_Y, R.EMBED_R)):
            ref = R.embed_reference(R.EMBED_IMAGES[i], y, r)
            seen.add((y, r))
            self.assertNotEqual(ref["yneg"], y)
            self.assertEqual(sum(ref["onehot_neg"]), 1)
            self.assertEqual(ref["onehot_neg"][ref["yneg"]], 1)
            self.assertEqual(ref["xneg"][:10], [float(v) for v in ref["onehot_neg"]])
            self.assertEqual(ref["xneg"][10:], R.EMBED_IMAGES[i][10:])
            self.assertEqual(ref["xpos"][y], 1.0)
        self.assertEqual(len(seen), 90)

    def test_fixture_heads_are_not_zero_or_one(self):
        for img in R.EMBED_IMAGES:
            self.assertTrue(all(0.25 < v < 1.0 for v in img[:10]))

    @unittest.skipIf(torch is None, "torch not installed in this interpreter")
    def test_matches_baseline_add_label(self):
        spec = importlib.util.spec_from_file_location("ffb", ROOT / "src" / "baselines" / "ff.py")
        ff = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ff)
        images = torch.tensor(R.EMBED_IMAGES[:10]).reshape(10, 1, 28, 28)
        y = torch.arange(10)
        offsets = torch.arange(1, 10).repeat(2)[:10]
        neg = ff.add_label(images, (y + offsets) % 10)
        for i in range(10):
            ref = R.embed_reference(R.EMBED_IMAGES[i], i, int(offsets[i]))
            self.assertEqual(neg[i].tolist(), [float(torch.tensor(v, dtype=torch.float32)) for v in ref["xneg"]])


@unittest.skipIf(np is None, "numpy not available (use the venv python)")
class TrainingReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.B = 8
        cls.model = {"W1": (rng.standard_normal((784, 128)) * 0.03).tolist(), "b1": (rng.standard_normal(128) * 0.03).tolist(),
                     "W2": (rng.standard_normal((128, 128)) * 0.08).tolist(), "b2": (rng.standard_normal(128) * 0.08).tolist()}
        cls.images = np.round(rng.random((cls.B, 784)) * 256) / 256
        cls.labels = rng.integers(0, 10, cls.B)
        cls.offsets = rng.integers(1, 10, cls.B)

    def test_sgd_constants(self):
        a, s = R.sgd_constants(0.01, 128)
        self.assertEqual(s, 13)
        self.assertAlmostEqual(a * 2 ** -s, 0.01 / 128, delta=1e-10)
        self.assertLess(abs(a * 2 ** -s / (0.01 / 128) - 1), 2e-6)     # vs 2.3 % for a plain 5-ulp constant

    def test_rows_use_baseline_label_embedding(self):
        X = R.build_rows(np, self.images, self.labels, self.offsets)
        self.assertEqual(X.shape, (2 * self.B, 784))
        for i in range(self.B):
            self.assertEqual(X[i, :10].tolist(), [float(j == self.labels[i]) for j in range(10)])
            self.assertEqual(X[self.B + i, :10].tolist(), [float(j == (self.labels[i] + self.offsets[i]) % 10) for j in range(10)])
            self.assertTrue(np.array_equal(X[i, 10:], self.images[i, 10:]))

    def test_step_matches_exact_update_formula(self):
        out = R.train_step(self.model, self.images, self.labels, self.offsets, "1")
        r = out["L1"]
        W = np.asarray(self.model["W1"])
        self.assertTrue(np.allclose(r["W_new"], W - 0.01 / self.B * r["dW"], atol=1e-15))
        # positive branch has dL/dg = -sigmoid(theta - g) -> dz coefficient -2 sigma
        self.assertTrue(np.all(r["delta_W"].shape == W.shape))

    def test_layer2_uses_updated_normalised_layer1(self):
        both = R.train_step(self.model, self.images, self.labels, self.offsets, "12")
        only2 = R.train_step(self.model, self.images, self.labels, self.offsets, "2")
        self.assertFalse(np.allclose(both["L2"]["g"], only2["L2"]["g"]))
        np.testing.assert_allclose(both["initial"]["W1"], only2["initial"]["W1"])

    def test_fixed_point_emulator_close_to_float(self):
        flt = R.train_step(self.model, self.images, self.labels, self.offsets, "12")
        fx = R.train_step(self.model, self.images, self.labels, self.offsets, "12", fixed="expected")
        for L in ("L1", "L2"):
            self.assertLess(np.max(np.abs(fx[L]["g"] - flt[L]["g"])), 80 * R.ULP)
            self.assertAlmostEqual(fx[L]["loss"], flt[L]["loss"], delta=5e-4)
            scale = np.max(np.abs(flt[L]["delta_W"]))
            self.assertLess(np.max(np.abs(fx[L]["delta_W"] - flt[L]["delta_W"])), 0.05 * scale + 2 * R.ULP)

    @unittest.skipIf(torch is None, "torch not installed in this interpreter")
    def test_matches_torch_autograd_with_baseline_loss(self):
        out = R.train_step(self.model, self.images, self.labels, self.offsets, "1")
        X = torch.tensor(R.build_rows(np, self.images, self.labels, self.offsets))
        W = torch.tensor(self.model["W1"], dtype=torch.float64, requires_grad=True)
        b = torch.tensor(self.model["b1"], dtype=torch.float64, requires_grad=True)
        g = F.relu(X @ W + b).square().sum(1)
        loss = F.softplus(2.0 - g[:self.B]).mean() + F.softplus(g[self.B:] - 2.0).mean()
        loss.backward()
        self.assertAlmostEqual(loss.item(), out["L1"]["loss"], places=12)
        np.testing.assert_allclose(W.grad.numpy() * 0.01, out["L1"]["delta_W"], atol=1e-14)
        np.testing.assert_allclose(b.grad.numpy() * 0.01, out["L1"]["delta_b"], atol=1e-14)

    @unittest.skipUnless((FIX / "batch.json").exists(), "fixtures not generated")
    def test_fixture_batch_is_the_documented_one(self):
        batch = json.loads((FIX / "batch.json").read_text())
        self.assertEqual(batch["batch_size"], 128)
        self.assertEqual(len(batch["labels"]), 128)
        self.assertTrue(all(1 <= o <= 9 for o in batch["fixed_offsets"]))
        scen = json.loads((FIX / "scenarios.json").read_text())
        self.assertEqual(scen["S1_init_L12"]["program_args"], ["train", "diag", "L12", "128", "fixed"])


if __name__ == "__main__":
    unittest.main()
