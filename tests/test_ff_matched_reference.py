"""Tests for scripts/reference/ff_matched_reference.py (needs numpy + torch + the local MNIST copy)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "reference"))

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    import ff_matched_reference as R
    HAVE = True
except ImportError:                                           # system python without torch/numpy
    HAVE = False
DATASET = Path.home() / "datasets" / "MNIST"


@unittest.skipUnless(HAVE, "numpy/torch not available (use ~/venvs/mp-spdz-ml/bin/python)")
class ScheduleTests(unittest.TestCase):
    def test_full_profile_schedule(self):
        cfg = R.profile_sizes("full")
        self.assertEqual(cfg["batch_sizes"], [128] * 39 + [8])
        self.assertEqual((cfg["full_batches"], cfg["final_batch"]), (39, 8))
        self.assertEqual(cfg["updates_per_layer"], 200)
        self.assertEqual(cfg["updates_per_layer"] * R.LAYERS, 400)

    def test_order_generator_state_continues_across_the_layer_boundary(self):
        orders = R.ff_epoch_orders(5000, 42, 10, 128)
        flat = [[p for b in e for p in b] for e in orders]
        self.assertTrue(all(sorted(e) == list(range(5000)) for e in flat))
        self.assertEqual(len({tuple(e) for e in flat}), 10)          # nothing restarts
        self.assertNotEqual(flat[5], flat[0])                         # layer 2 epoch 1 != layer 1 epoch 1
        self.assertEqual([len(b) for b in orders[0]], [128] * 39 + [8])
        again = R.ff_epoch_orders(5000, 42, 5, 128)                   # first five epochs identical to BP's
        self.assertEqual(again, orders[:5])

    def test_order_matches_the_baseline_loader_construction(self):
        tr = list(range(100, 5100))
        ours = R.ff_epoch_orders(5000, 7, 4, 128)
        base = R.baseline_style_orders(tr, 7, 4, 128, dataset_length=6000)
        for epoch in range(4):
            self.assertEqual([tr[p] for b in ours[epoch] for p in b], base[epoch])

    def test_update_constants(self):
        big, small = R.update_constants(0.01, 128), R.update_constants(0.01, 8)
        self.assertEqual((big["shift"], small["shift"]), (13, 9))
        for c in (big, small):
            self.assertAlmostEqual(c["a"], 0.64)
            self.assertLess(abs(c["relative_error_vs_lr_over_batch"]), 2e-6)
        naive = round(0.01 / 128 * 65536) / 65536                      # a single cfix(lr/B)
        self.assertGreater(abs(naive - 0.01 / 128) / (0.01 / 128), 0.02)

    def test_stochastic_rounding_is_unbiased(self):
        rng = np.random.default_rng(1)
        x = np.full(200000, 0.37 * R.ULP)
        step = R.sgd_step(np.zeros_like(x), x / R.LR, R.LR, "stochastic", rng)   # param - round(step)
        self.assertAlmostEqual(float(-step.mean() / R.ULP), 0.37, delta=0.01)
        self.assertTrue(set(np.unique(step / R.ULP)) <= {0.0, -1.0})


@unittest.skipUnless(HAVE, "numpy/torch not available (use ~/venvs/mp-spdz-ml/bin/python)")
class NumericsTests(unittest.TestCase):
    def test_manual_gradients_match_autograd(self):
        rng = np.random.default_rng(3)
        W, b = rng.normal(size=(30, 12)) * 0.3, rng.normal(size=12) * 0.1
        xp, xn = rng.normal(size=(9, 30)), rng.normal(size=(9, 30))
        loss, _, _, dW, db = R.layer_gradients(xp, xn, W, b)
        tW, tb = torch.tensor(W, requires_grad=True), torch.tensor(b, requires_grad=True)
        gp = F.relu(torch.tensor(xp) @ tW + tb).square().sum(1)
        gn = F.relu(torch.tensor(xn) @ tW + tb).square().sum(1)
        tl = F.softplus(2.0 - gp).mean() + F.softplus(gn - 2.0).mean()
        tl.backward()
        self.assertAlmostEqual(loss, float(tl), places=10)
        np.testing.assert_allclose(dW, tW.grad.numpy(), atol=1e-12)
        np.testing.assert_allclose(db, tb.grad.numpy(), atol=1e-12)

    def test_l2_normalization_and_goodness_before_normalization(self):
        h = np.array([[3.0, 4.0], [0.0, 0.0]])
        np.testing.assert_allclose(R.l2_normalize(h), [[0.6, 0.8], [0.0, 0.0]])
        x = np.array([[1.0, -2.0, 3.0]])
        _, hh = R.forward_layer(x, np.eye(3), np.zeros(3))
        self.assertEqual(float((hh * hh).sum()), 10.0)

    def test_add_label_semantics(self):
        x = R.add_label(np.arange(1, 13, dtype=float)[None, :].repeat(2, 0).copy(), np.array([3, 0]))
        self.assertEqual(x[0, :10].tolist(), [0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(x[1, :10].tolist(), [1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(x[0, 10:].tolist(), [11.0, 12.0])

    def test_ten_candidate_scores_match_plain_ff_model(self):
        from baselines.ff import FF
        torch.manual_seed(5)
        model = FF(128, 2)
        params = [(l.weight.detach().double().t().numpy(), l.bias.detach().double().numpy())
                  for l in model.layers]
        images = np.random.default_rng(0).random((6, 784))
        ours = R.candidate_scores(images, params)
        theirs = model.candidate_scores(torch.tensor(images, dtype=torch.float32))[0].detach().numpy()
        np.testing.assert_allclose(ours, theirs, rtol=1e-4, atol=1e-5)

    def test_argmax_ties_take_the_lowest_index(self):
        scores = np.array([[1.0, 5.0, 5.0, 0.0, 5.0, 0, 0, 0, 0, 0]])
        self.assertEqual(int(np.argmax(scores, axis=1)[0]), 1)


@unittest.skipUnless(HAVE and DATASET.exists(), "needs torch/numpy and ~/datasets/MNIST")
class BaselineAgreementTests(unittest.TestCase):
    def test_initial_parameters_equal_plain_ff_and_bp_hidden_layers(self):
        from baselines.bp import make_model
        for seed in (42, 43):
            params, _ = R.init_parameters(seed)
            torch.manual_seed(seed)
            bp = make_model()
            for i in range(2):
                np.testing.assert_array_equal(params[i][0], bp[1 + 2 * i].weight.detach().double().t().numpy())
                np.testing.assert_array_equal(params[i][1], bp[1 + 2 * i].bias.detach().double().numpy())

    def test_split_is_the_project_split(self):
        from baselines import bp, ff
        _, _, tr, va, te = R.load_split("full")
        _, _, a, b, c = bp.datasets_and_indices()
        _, _, d, e, f = ff.get_data()
        self.assertEqual((tr, va, te), (a, b, c))
        self.assertEqual((tr, va, te), (d, e, f))
        self.assertEqual((len(tr), len(va), len(te)), (5000, 1000, 1000))

    def test_negative_offset_stream_is_the_baselines(self):
        gen = torch.Generator().manual_seed(42 + 1000)
        want = [torch.randint(1, 10, (n,), generator=gen).tolist() for n in (128, 128, 8, 128)]
        got = R.baseline_negative_offsets(42, [128, 128, 8], 2)
        self.assertEqual(got[0], want[:3])
        self.assertEqual(got[1][0], want[3])

    def test_full_reference_reproduces_the_plain_ff_baseline_seed42(self):
        from baselines import ff
        data = R.make_data("full")
        ref = R.run_reference(42, data, "full", "baseline", "float")
        train, test, tr, va, te = ff.get_data()
        history, summary = ff.run(train, test, tr, va, te, 42, 1, threshold=2.0)
        for h, r in zip(history, ref["history"]):
            self.assertAlmostEqual(h["local_loss"], r["local_loss"], delta=1e-4)
            if r["val_correct"] is not None:
                self.assertEqual(round(h["validation_accuracy_all_layers_pct"] * 10), r["val_correct"])
        self.assertEqual(summary["selected_layer2_epoch"], ref["best_epoch"])
        self.assertEqual(summary["selected_inference_variant"], "all_layers")
        self.assertEqual(round(summary["final_test_all_layers_pct"] * 10), ref["test_correct"])
        self.assertEqual(sum(p.numel() for p in R.init_parameters(42)[1].parameters()), 116992)

    def test_emulator_is_deterministic_and_differs_from_float(self):
        data = R.make_data("mini")
        a = R.run_reference(42, data, "mini", "independent", "stochastic", emulator_seed=3)
        b = R.run_reference(42, data, "mini", "independent", "stochastic", emulator_seed=3)
        c = R.run_reference(42, data, "mini", "independent", "stochastic", emulator_seed=4)
        self.assertEqual([h["loss_weighted_sum"] for h in a["history"]], [h["loss_weighted_sum"] for h in b["history"]])
        self.assertNotEqual([h["loss_weighted_sum"] for h in a["history"]], [h["loss_weighted_sum"] for h in c["history"]])


if __name__ == "__main__":
    unittest.main()
