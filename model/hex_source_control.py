"""Matched glyph-wise reconstruction and ground-truth supervision controls."""

import hashlib
import logging

import torch
from torch import nn
from torch.nn import functional as F


def validate_control(config):
    mode = config.get("hex_source_control")
    if mode is None:
        return
    weights = config["loss_config"]["weights"]
    model = config["model_config"]
    if (mode not in {"reconstruction", "labels"}
            or config["dataloader"] != "hex_digits_dataloader"
            or model.get("decoder_style_mode") != "fragment"
            or model["n_atoms"] != 16 or config["method"] != "V3"
            or config.get("loss_schedules") or config.get("representation_distillation")
            or config["loss_config"].get("rank_regularization", {}).get("enabled")
            or {k: v for k, v in weights.items() if v} != {"recon_loss": 1, "commit_loss": .1}):
        raise ValueError("Hex source controls require K16, individual decoding and recon + .1 commit")


class GlyphBatches:
    """Shuffle all train fragments without replacement, independently of the model RNG.

    Decode each page once. Keeping uint8 pixels in host RAM (~5.5 GiB) avoids
    reopening a PNG for each of its 16 glyphs across all 60 epochs.
    """

    def __init__(self, loader, seed):
        self.loader = loader
        self.seed = seed
        self.cache = None

    def __len__(self):
        return len(self.loader)

    def _read(self):
        n = len(self.loader.dataset) * 16
        pixels = torch.empty((n, 3, 48, 32), dtype=torch.uint8)
        content = torch.empty(n, dtype=torch.long)
        style = torch.empty_like(content)
        start = 0
        for x, c, s in self.loader:
            stop = start + c.numel()
            pixels[start:stop].copy_(((x.flatten(0, 1) + 1) * 127.5).round())
            content[start:stop].copy_(c.flatten())
            style[start:stop].copy_(s.flatten())
            start = stop
        if start != n:
            raise RuntimeError("Incomplete HexDigits training cache")
        return pixels, content, style

    def epoch_batches(self, epoch):
        if self.cache is None:
            self.cache = self._read()
        pixels, content, style = self.cache
        order = torch.randperm(len(pixels), generator=torch.Generator().manual_seed(self.seed + epoch))
        logging.info("Glyph order epoch=%d sha256=%s", epoch, hashlib.sha256(order.numpy()).hexdigest())
        for ids in order.split(self.loader.batch_size * 16):
            # Retain the two leading dimensions for the original diagnostic API.
            batch = ids.reshape(-1, 16)
            images = pixels[batch].float().div_(255).sub_(.5).div_(.5)
            yield images, content[batch], style[batch]


class FactorHeads(nn.Module):
    """Training-only classifiers. Their outputs never enter the decoder."""

    def __init__(self, model_config, n_styles):
        super().__init__()
        self.content = nn.Linear(model_config["d_emb_c"], model_config["n_atoms"])
        self.style = nn.Linear(model_config["d_emb_s"], n_styles)

    def add_losses(self, losses, quantized, style, c_labels, s_labels):
        for name, logits, labels in (
            ("content", self.content(quantized.flatten(0, 1)), c_labels),
            ("style", self.style(style.flatten(0, 1)), s_labels),
        ):
            targets = labels.flatten().to(logits.device)
            ce = F.cross_entropy(logits, targets)
            losses[name + "_ce"] = ce
            losses[name + "_accuracy"] = (logits.detach().argmax(-1) == targets).float().mean()
            losses["total_loss"] = losses["total_loss"] + ce
        if not torch.isfinite(losses["total_loss"]):
            raise ValueError("Nonfinite supervised objective")
