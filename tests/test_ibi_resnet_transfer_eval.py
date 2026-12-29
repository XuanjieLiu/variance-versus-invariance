"""Synthetic CPU checks for both directions of IBI adaptation."""
import unittest

import torch
from torch.nn.functional import one_hot

from ibi_resnet.transfer_eval import Evaluator, _cells, _donors


def samples(chars, n):
    cs = torch.arange(chars * 8).repeat(n)
    cs = cs[torch.randperm(len(cs), generator=torch.Generator().manual_seed(13))]
    c, s = cs // 8, cs % 8
    x = torch.cat([one_hot(c, 16), one_hot(s, 16)], dim=1)
    return x.float().reshape(-1, 1, 4, 8), c, s


class Identity(torch.nn.Module):
    def encode(self, x):
        return x.flatten(1).chunk(2, dim=1)

    def decode(self, zc, zs):
        return torch.cat([zc, zs], 1).reshape(-1, 1, 4, 8)


class TestTransfer(unittest.TestCase):
    def test_swaps(self):
        for chars in (6, 16):
            data = _, c, s = samples(chars, 256)
            cells = _cells(data, chars)
            parity = (torch.arange(chars)[:, None] + torch.arange(8)) % 2 == 0
            mixed = parity.clone()
            mixed[:2, :2].logical_not_()
            for mask in (parity, ~parity, mixed):
                a, b = _donors(cells, mask)
                expected = cells[mask].flatten().sort().values
                self.assertTrue(torch.equal(a.sort().values, expected))
                self.assertTrue(torch.equal(b.sort().values, expected))
                held = cells[~mask].flatten()
                self.assertTrue(torch.equal(c[a], c[held]))
                self.assertTrue(torch.equal(s[b], s[held]))
                for row in (8 * c[b] + s[a]).view(-1, 256):
                    counts = row.unique(return_counts=True)[1]
                    self.assertEqual(len(counts), 4 * (chars // 2))
                    self.assertLessEqual(int(counts.max() - counts.min()), 1)

    def test_fixed_readouts(self):
        model = Identity().train()
        for chars, classes, branch in [(6, 8, "zs"), (16, 16, "zc")]:
            mask = (torch.arange(chars)[:, None] + torch.arange(8)) % 2 == 0
            ev = Evaluator(model, samples(16, 2), samples(16, 3),
                           samples(chars, 2), samples(chars, 32), mask)
            metrics = ev.evaluate(model)
            self.assertTrue(model.training)
            self.assertEqual(ev.probes["probe"]["w"].shape[-1], classes)
            for group in ("old", "visible", "held"):
                self.assertEqual(metrics[group + "_probe"], 1.)
                self.assertEqual(metrics[group + "_probe_" + branch], 1.)
                self.assertEqual(metrics[group + "_self_joint"], 1.)
            self.assertEqual(metrics["held_swap_joint"], 1.)
            self.assertEqual(metrics["held_swap_char_from_style_donor"], 0.)
            self.assertEqual(metrics["held_swap_color_from_content_donor"], 0.)
