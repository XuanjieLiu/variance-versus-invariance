"""CPU checks for matched validation and independent donor controls."""
import math
import unittest

import torch
from torch import nn
from torch.nn.functional import one_hot

from ibi_resnet.evaluate import _split, evaluate
from ibi_resnet.model import objective


def pages(n=2):
    # Whole pages with alternating character orders and one-hot images.
    c = (torch.arange(16)[None] + torch.arange(8 * n)[:, None]).flatten() % 16
    s = torch.arange(8).repeat(n).repeat_interleave(16)
    pixels = torch.cat([one_hot(c, 16), one_hot(s, 8)], dim=1)
    return pixels.float().reshape(-1, 3, 2, 4), c, s


class Toy(nn.Module):
    def __init__(self, bypass=False):
        super().__init__()
        self.bypass = bypass
        self.bn = nn.BatchNorm1d(24)

    def decode(self, zc, zs):
        v = zs if self.bypass else torch.cat([zc, zs], dim=1)
        return v.reshape(-1, 3, 2, 4)

    def forward(self, x):
        torch.rand(1)  # Verify restoring RNG even if the forward consumes it.
        z = x.flatten(1)
        self.bn(z)
        c, s = z.split([16, 8], dim=1)
        zc, zs = (c * 0, z) if self.bypass else (c, s)
        return {"recon": self.decode(zc, zs), "zc": zc, "zs": zs,
                "content_logits": c, "style_logits": s,
                "joint_logits": (c[:, :, None] + s[:, None]).flatten(1)}


class TestEval(unittest.TestCase):
    def test_split(self):
        _, c, s = pages(66)
        fit, score = _split(c, s, 32)
        self.assertEqual((len(fit), len(score)), (4096, 4096))
        self.assertFalse(set((fit // 16).tolist()) & set((score // 16).tolist()))
        self.assertTrue(torch.equal(c[fit], c[score]))
        self.assertTrue(torch.equal(s[fit], s[score]))
        self.assertTrue(torch.equal((s[fit] * 16 + c[fit]).bincount(), torch.full((128,), 32)))

    def test_controls(self):
        val = x, c, s = pages()
        model = Toy().train()
        model.bn.eval()
        for arm in ("content", "joint", "factorized", "entangled"):
            expected = objective(model(x), x, c, s, arm)
            rng = torch.get_rng_state()
            stats = evaluate(model, val, arm, batch_size=51)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(model.training)
            self.assertFalse(model.bn.training)
            self.assertEqual(stats["probe_n_score"], 128)
            for k in expected:
                self.assertAlmostEqual(float(expected[k]), stats[k], places=5)
            for k in ("c_from_zc", "s_from_zs", "real_joint", "self_joint", "swap_joint"):
                self.assertEqual(stats[k], 1.0)
            self.assertEqual(stats["swap_char_from_style_donor"], 0.0)
            self.assertEqual(stats["swap_color_from_content_donor"], 0.0)

    def test_bypass_and_zero_variance(self):
        model = Toy(bypass=True).train()
        stats = evaluate(model, pages(4), "content")
        self.assertTrue(model.bn.training)
        self.assertEqual(model.bn.num_batches_tracked.item(), 0)
        self.assertTrue(all(map(math.isfinite, stats.values())))
        self.assertEqual(stats["swap_char_from_style_donor"], 1.0)
        self.assertEqual(stats["swap_joint"], 0.0)
        self.assertEqual(stats["swap_color"], 1.0)
        self.assertEqual(stats["c_from_zs"], 1.0)
        self.assertEqual(stats["c_from_zc"], 1 / 16)

    def test_restores_on_error(self):
        model = Toy().train()
        rng = torch.get_rng_state()
        with self.assertRaises(ValueError):
            evaluate(model, pages(1), "content")
        self.assertTrue(model.bn.training)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
