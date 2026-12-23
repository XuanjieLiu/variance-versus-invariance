import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from dataloader.hex_digits_dataloader import C_LIST, S_LIST, HexDigitsDataset
from ibi_resnet.data import load_split
from ibi_resnet.model import ResNetAE, objective


class ResNetSourceTests(unittest.TestCase):
    def test_cache_matches_page_loader_and_keeps_styles_balanced(self):
        with tempfile.TemporaryDirectory() as folder:
            split = Path(folder) / "train"
            split.mkdir()
            entries = []
            rng = np.random.default_rng(0)
            for style in S_LIST:
                for _ in range(2):
                    text = "".join(rng.permutation(C_LIST))
                    name = f"{text}_{style}.png"
                    pixels = rng.integers(0, 256, (48, 512, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(split / name)
                    entries.append(dict(split="train", path="train/" + name,
                                        text=text, style=style))
            manifest = {
                "dataset": "HexDigitsV2", "alphabet": "".join(C_LIST),
                "label_values": {ch: i for i, ch in enumerate(C_LIST)},
                "styles": S_LIST, "entries": entries, "page_size": [512, 48],
                "fragment_size": [32, 48], "pages_per_style": {"train": 2},
                "content_style_counts": {"train": {ch: dict.fromkeys(S_LIST, 2)
                                                    for ch in C_LIST}},
            }
            (split.parent / "manifest.json").write_text(json.dumps(manifest))
            pages = HexDigitsDataset(split)
            pages.png_paths.sort()
            x, c, s = load_split(split, workers=0)
            self.assertTrue(all(t.is_contiguous() for t in (x, c, s)))
            for i in range(len(pages)):
                for flat, page in zip((x, c, s), pages[i]):
                    self.assertTrue(torch.equal(flat[16*i:16*i+16], page))
            raw, c, s = load_split(split, max_pages=8, uint8=True, workers=0)
            self.assertEqual(raw.dtype, torch.uint8)
            self.assertEqual(torch.bincount(8*c + s).tolist(), [1]*128)
            normalized, c2, s2 = load_split(split, max_pages=8, workers=0)
            self.assertTrue(torch.equal(c, c2) and torch.equal(s, s2))
            self.assertTrue(torch.equal(raw.float() / 127.5 - 1., normalized))
            with self.assertRaises(ValueError):
                load_split(split, max_pages=7, workers=0)

    def test_splits_and_decoder(self):
        model = ResNetAE().eval()
        with torch.no_grad():
            x = torch.rand(4, 3, 48, 32)
            out = model(x)
            self.assertEqual(out["zc"].shape, (4, 128))
            self.assertEqual(out["zs"].shape, (4, 128))
            self.assertEqual(out["recon"].shape, x.shape)
            self.assertTrue(torch.equal(out["recon"], model.decode(out["zc"], out["zs"])))
            self.assertLessEqual(out["recon"].abs().max().item(), 1.)

    def test_objectives_and_unused_heads(self):
        x = torch.zeros(128, 3, 1, 1)
        c, s = torch.arange(16).repeat_interleave(8), torch.arange(8).repeat(16)
        for arm in ("content", "factorized", "joint", "entangled"):
            second = (s + c) % 8 if arm == "entangled" else s
            def logits(t, size):
                return F.one_hot(t, size).float().requires_grad_()
            out = {"recon": torch.ones_like(x, requires_grad=True),
                   "content_logits": logits(c, 16), "style_logits": logits(second, 8),
                   "joint_logits": logits(c * 8 + s, 128)}
            losses = objective(out, x, c, s, arm)
            expected = F.cross_entropy(out["content_logits"], c)
            if arm == "joint":
                expected = F.cross_entropy(out["joint_logits"], 8*c + s)
            elif arm != "content":
                expected = expected + F.cross_entropy(out["style_logits"], second)
            self.assertEqual(losses["loss"].item(), (expected + 1).item())
            self.assertEqual(losses["acc"].item(), 1.)
            losses["loss"].backward()
            self.assertIsNotNone(out["recon"].grad)
            self.assertEqual(out["content_logits"].grad is None, arm == "joint")
            self.assertEqual(out["joint_logits"].grad is None, arm != "joint")
            self.assertEqual(out["style_logits"].grad is None, arm in ("joint", "content"))
        with self.assertRaises(ValueError):
            objective(out, x, c, s, "unknown")
