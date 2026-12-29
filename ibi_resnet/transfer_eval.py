"""Fixed source readouts and disjoint, output-space diagnostics for the Hex OOD pilot."""
from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F


@contextmanager
def _evaluation(model):
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes:
            module.training = mode


def _cells(data, n_chars=16):
    """Indices in [character, color, within-cell occurrence] order."""
    x, c, s = data
    if not len(x) or c.shape != s.shape or c.shape != (len(x),):
        raise ValueError("Bad evaluation set dimensions")
    if not ((0 <= c) & (c < n_chars) & (0 <= s) & (s < 8)).all():
        raise ValueError("Out-of-range character or color")
    key = 8 * c + s
    if not key.bincount(minlength=n_chars * 8).eq(len(x) // (n_chars * 8)).all():
        raise ValueError("Expected a complete, balanced evaluation set")
    return key.argsort(stable=True).reshape(n_chars, 8, -1)


def _donors(cells, visible):
    """Map each held target to a character donor and a color donor.

    Per target cell, cycle through all 4 x (8 or 3) visible donor cell
    pairs. Both maps use every visible test crop exactly once.
    """
    if (visible.shape not in ((16, 8), (6, 8)) or visible.dtype != torch.bool
            or cells.shape[:2] != visible.shape or not visible.sum(1).eq(4).all()
            or not visible.sum(0).eq(len(visible) // 2).all()):
        raise ValueError("Expected a balanced half-visible 16x8 or 6x8 support")
    n = cells.shape[-1]
    if len(visible) == 16 and n % 32:
        raise ValueError("Need complete blocks of 32 repeats for held-out swaps")
    by_char = visible.nonzero()[:, 1].reshape(len(visible), 4)
    by_color = visible.T.nonzero()[:, 1].reshape(8, -1)
    c, s = (~visible).nonzero().T.unsqueeze(-1)
    color_rank = (~visible).cumsum(1)[c, s] - 1
    char_rank = (~visible).cumsum(0)[c, s] - 1
    r = torch.arange(n, device=cells.device)
    if len(visible) == 16:
        # Preserve the original new-color pilot's exact ordering.
        base, i, j = (r // 32) * 32, r // 8 % 4, r % 8
        a = cells[c, by_char[c, i], base + color_rank * 8 + j]
        b = cells[by_color[s, j], s, base + char_rank * 4 + i]
    else:
        # At every repeat, cyclically permute each row's four eligible
        # donors and each column's three. Coprime periods cover all twelve
        # pairs once per cycle, hence 21 or 22 examples each at n=256.
        i, j = (r + color_rank) % 4, (r + char_rank) % 3
        a = cells[c, by_char[c, i], r]
        b = cells[by_color[s, j], s, r]
    expected = cells[visible].flatten().sort().values
    if not all(torch.equal(ids.flatten().sort().values, expected) for ids in (a, b)):
        raise RuntimeError("Swap donors must be permutations of the visible glyphs")
    return a.flatten(), b.flatten()


def _encode(model, x):
    return torch.cat([torch.cat(model.encode(batch), dim=1) for batch in x.split(512)])


def _features(z):
    zc, zs = z.chunk(2, dim=1)
    return {"probe": z, "probe_zc": zc, "probe_zs": zs}


def _ridge(z, labels, n_classes=16):
    # Match the source diagnostics. The fit set is class-balanced.
    z = z.double()
    mu = z.mean(0)
    rms = (z - mu).square().mean().sqrt().clamp_min(1e-7)
    x = (z - mu) / rms
    y = F.one_hot(labels.long(), n_classes).double()
    gram = x.T @ x / len(x)
    gram.diagonal().add_(0.01)
    w = torch.linalg.solve(gram, x.T @ (y - y.mean(0)) / len(x))
    return {"mu": mu, "rms": rms, "w": w}


def _templates(data, n_chars=16):
    # Each bank is fit on its own validation split. No test input fits a template.
    x = data[0]
    bank = x[_cells(data, n_chars).reshape(n_chars * 8, -1)].float().mean(1).flatten(1)
    return bank.T.contiguous(), bank.square().sum(1)


def _classify(bank, images):
    matrix, norms = bank
    distances = norms - 2 * (images.float().flatten(1) @ matrix)
    return distances.argmin(1)


def _accuracy(pred, c, s, name):
    char, color = pred // 8 == c, pred % 8 == s
    return {name + "_char": char.float().mean(), name + "_color": color.float().mean(),
            name + "_joint": (char & color).float().mean()}


class Evaluator:
    """Construct on the source model once. No readout is refit during adaptation."""

    def __init__(self, model, old_fit, old_score, new_fit, new_score, mask):
        self.old, self.new = old_score, new_score
        if mask.shape not in ((16, 8), (6, 8)):
            raise ValueError("Expected new colors (16x8) or new characters (6x8)")
        n_chars = len(mask)
        self.probe_target = "color" if n_chars == 6 else "character"
        cells = _cells(new_score, n_chars)
        mask = mask.to(cells.device)
        self.a, self.b = _donors(cells, mask)
        self.visible = cells[mask].flatten()
        self.held = cells[~mask].flatten()
        self.old_ids = _cells(old_score).flatten()
        self.old_bank = _templates(old_fit)
        self.new_bank = _templates(new_fit, n_chars)
        with _evaluation(model):
            z = _encode(model, old_fit[0])
            labels, n_classes = (old_fit[2], 8) if n_chars == 6 else (old_fit[1], 16)
            self.probes = {name: _ridge(feats, labels, n_classes)
                           for name, feats in _features(z).items()}
        self.old_real = _classify(self.old_bank, old_score[0])
        self.new_real = _classify(self.new_bank, new_score[0])

    def _measure(self, model, data, bank, real, groups):
        x, c, s = data
        z = _encode(model, x)
        preds = {}
        for name, feats in _features(z).items():
            p = self.probes[name]
            logits = ((feats.double() - p["mu"]) / p["rms"]) @ p["w"]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Invalid fixed probe logits")
            preds[name] = logits.argmax(1)
        errors, classes = [], []
        for zb, xb in zip(z.split(512), x.split(512)):
            out = model.decode(*zb.chunk(2, dim=1))
            errors.append((out.float() - xb).square().mean((1, 2, 3)))
            classes.append(_classify(bank, out))
        errors, classes = torch.cat(errors), torch.cat(classes)
        metrics = {}
        for prefix, ids in groups.items():
            ci, si = c[ids], s[ids]
            metrics[prefix + "_mse"] = errors[ids].mean()
            target = si if self.probe_target == "color" else ci
            for name, pred in preds.items():
                metrics[prefix + "_" + name] = pred[ids].eq(target).float().mean()
            metrics.update(_accuracy(real[ids], ci, si, prefix + "_real"))
            metrics.update(_accuracy(classes[ids], ci, si, prefix + "_self"))
        return metrics, z

    def evaluate(self, model):
        with _evaluation(model):
            metrics, _ = self._measure(model, self.old, self.old_bank, self.old_real,
                                       {"old": self.old_ids})
            new, z = self._measure(model, self.new, self.new_bank, self.new_real,
                                   {"visible": self.visible, "held": self.held})
            metrics.update(new)
            zc, zs = z.chunk(2, dim=1)
            classes, valid = [], []
            for a, b in zip(self.a.split(512), self.b.split(512)):
                out = model.decode(zc[a], zs[b])
                valid.append(torch.isfinite(out).all())
                classes.append(_classify(self.new_bank, out))
            if not torch.stack(valid).all():
                raise FloatingPointError("Nonfinite swapped reconstruction")
            pred = torch.cat(classes)
            _, c, s = self.new
            metrics.update(_accuracy(pred, c[self.held], s[self.held], "held_swap"))
            metrics["held_swap_char_from_style_donor"] = (pred // 8 == c[self.b]).float().mean()
            metrics["held_swap_color_from_content_donor"] = (pred % 8 == s[self.a]).float().mean()
            result = dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))
            if not all(map(math.isfinite, result.values())):
                raise FloatingPointError("Nonfinite transfer diagnostic")
            return result
