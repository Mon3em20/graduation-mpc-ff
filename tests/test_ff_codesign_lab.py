"""Unit tests for the isolated FF co-design lab (experiments/ff_codesign/ff_lab.py).

Plaintext only; no MP-SPDZ.  Skips when torch/torchvision/MNIST are unavailable.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "ff_codesign"))
sys.path.insert(0, str(ROOT))

try:
    import torch
    import torch.nn.functional as F
    import ff_lab as L
    from src.baselines import ff as base
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"torch/lab unavailable: {exc}")


class LossTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.gp = (torch.rand(64, generator=g) * 6).requires_grad_()
        self.gn = (torch.rand(64, generator=g) * 6).requires_grad_()

    def test_threshold_matches_baseline_formula(self):
        cfg = L.Cfg()
        ref = F.softplus(2.0 - self.gp).mean() + F.softplus(self.gn - 2.0).mean()
        self.assertAlmostEqual(L.local_loss(self.gp, self.gn, cfg).item(), ref.item(), places=6)

    def test_symba_value_and_gradient(self):
        for alpha in (0.25, 1.0, 2.0):
            cfg = L.Cfg(loss="symba", alpha=alpha)
            gp, gn = self.gp.detach().clone().requires_grad_(), self.gn.detach().clone().requires_grad_()
            L.local_loss(gp, gn, cfg).backward()
            delta = gp.detach() - gn.detach()
            s = torch.sigmoid(-alpha * delta)              # the ONLY nonlinearity the gradient needs
            n = delta.numel()
            torch.testing.assert_close(gp.grad, -alpha * s / n)
            torch.testing.assert_close(gn.grad, alpha * s / n)       # exactly opposite: symmetric gradient

    def test_symba_is_threshold_free(self):
        a = L.local_loss(self.gp.detach(), self.gn.detach(), L.Cfg(loss="symba", theta=0.5))
        b = L.local_loss(self.gp.detach(), self.gn.detach(), L.Cfg(loss="symba", theta=9.0))
        self.assertEqual(a.item(), b.item())

    def test_meansq_with_scaled_alpha_equals_sumsq_for_symba(self):
        h = torch.rand(8, 128) * 2
        hp = h
        hn = h * 0.5
        sum_cfg = L.Cfg(loss="symba", alpha=1.0, goodness="sumsq")
        mean_cfg = L.Cfg(loss="symba", alpha=1.0, goodness="meansq")
        a = L.local_loss(L.goodness_fn(hp, sum_cfg), L.goodness_fn(hn, sum_cfg), sum_cfg)
        b = L.local_loss(L.goodness_fn(hp, mean_cfg), L.goodness_fn(hn, mean_cfg), mean_cfg)
        self.assertAlmostEqual(a.item(), b.item(), places=5)


class NormalisationTests(unittest.TestCase):
    def test_fixed_scale_is_a_public_constant_and_foldable_into_next_weights(self):
        torch.manual_seed(1)
        h, W, b = torch.rand(5, 128), torch.randn(128, 128), torch.randn(128)
        c = 2.0 ** -0.5
        cfg = L.Cfg(norm="fixed")
        lhs = L.apply_norm(h, cfg) @ W + b
        rhs = h @ (c * W) + b                         # no secure operation: c folded into W2
        torch.testing.assert_close(lhs, rhs)

    def test_l2_matches_baseline(self):
        h = torch.rand(7, 128)
        torch.testing.assert_close(L.apply_norm(h, L.Cfg()), base.normalized(h))


class ReparametrisationTests(unittest.TestCase):
    def test_secure_fixednorm_program_semantics_equal_lab_fixed_scale(self):
        """Secure variant: input h1 (unscaled), W2' = c W2, weight step lr*c^2, bias step lr  ==  lab: input c*h1, W2, step lr."""
        torch.manual_seed(5)
        c, lr, theta = 2.0 ** -0.5, 0.03, 2.0
        self.assertAlmostEqual(c * c, 1.0 / theta)
        h1p, h1n = torch.rand(16, 128), torch.rand(16, 128) * 0.7
        W, b = torch.randn(128, 128) * 0.1, torch.randn(128) * 0.1
        cfg = L.Cfg()

        def loss_of(inp_p, inp_n, W_, b_):
            gp = F.relu(inp_p @ W_ + b_).square().sum(1)
            gn = F.relu(inp_n @ W_ + b_).square().sum(1)
            return L.local_loss(gp, gn, cfg)

        W1_, b1_ = W.clone().requires_grad_(), b.clone().requires_grad_()          # lab: c*h1 input, lr for both
        loss_of(c * h1p, c * h1n, W1_, b1_).backward()
        W_lab, b_lab = W1_ - lr * W1_.grad, b1_ - lr * b1_.grad
        W2_, b2_ = (c * W).requires_grad_(), b.clone().requires_grad_()            # secure: raw h1, W' = cW
        loss_of(h1p, h1n, W2_, b2_).backward()
        W_sec, b_sec = W2_ - lr * c * c * W2_.grad, b2_ - lr * b2_.grad
        torch.testing.assert_close(W_sec.detach(), (c * W_lab).detach(), rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(b_sec.detach(), b_lab.detach(), rtol=1e-5, atol=1e-7)


class NegativeTests(unittest.TestCase):
    def test_public_offset_never_hits_true_label_and_is_uniform(self):
        g = torch.Generator().manual_seed(3)
        y = torch.randint(0, 10, (90000,), generator=g)
        r = torch.randint(1, 10, y.shape, generator=g)
        neg = (y + r) % 10
        self.assertEqual((neg == y).sum().item(), 0)
        hist = torch.bincount(r, minlength=10)[1:].float()
        chi2 = (((hist - hist.mean()) ** 2) / hist.mean()).sum().item()
        self.assertLess(chi2, 26.12)                  # chi2(8) 0.1 % critical value
        # r independent of y: per-label offset histograms are all flat
        for label in range(10):
            hl = torch.bincount(r[y == label], minlength=10)[1:].float()
            self.assertLess((((hl - hl.mean()) ** 2) / hl.mean()).sum().item(), 40.0)

    def test_baseline_hard_sampler_never_samples_true_label(self):
        g, h = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
        y = torch.randint(0, 10, (20000,), generator=g)
        logits = torch.randn(20000, 10, generator=g) * 3
        neg = base.sample_negative_labels(y, g, "neutral_softmax_hard", logits, h)
        self.assertEqual((neg == y).sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
