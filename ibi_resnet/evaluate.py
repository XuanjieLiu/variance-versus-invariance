"""Source-only diagnostics. Probe scores never select a training checkpoint."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from .model import objective


N_C, N_S = 16, 8


def _split(c, s, requested):
    """Select disjoint pages in [style, repeat, character] order.

    Each source page contains each character once. The kth occurrence of
    every character of a given color thus comes from the same page. Use
    one permutation per color, shared by all 16 characters.
    """
    key = (N_C * s + c).cpu()
    counts = key.bincount(minlength=N_C * N_S).reshape(N_S, N_C)
    n = min(requested, int(counts.min()) // 2)
    if n < 1 or not (counts == counts[:, :1]).all():
        raise ValueError("Need at least two complete HexDigits pages per color")
    rng = np.random.default_rng(0)
    cells = key.argsort(stable=True).split(counts.sum(1).tolist())
    by_color = []
    for cell in cells:
        pages = cell.reshape(N_C, -1).T
        ids = rng.permutation(len(pages))[: 2 * n]
        by_color.append(pages[ids])
    bank = torch.stack(by_color).to(c.device)
    return bank[:, :n].reshape(-1), bank[:, n:].reshape(-1)


def _readout(fit_z, score_z, fit_y, c, s):
    """Joint ridge fit for two linear probes, using fit statistics only."""
    x, t = fit_z.double(), score_z.double()
    mu = x.mean(0)
    rms = (x - mu).square().mean().sqrt().clamp_min(1e-7)
    x, t = (x - mu) / rms, (t - mu) / rms
    gram = x.T @ x / len(x)
    gram.diagonal().add_(0.01)
    # Balanced classes give a common intercept within each task.
    w = torch.linalg.solve(gram, x.T @ (fit_y - fit_y.mean(0)) / len(x))
    char, color = (t @ w).split([N_C, N_S], dim=1)
    return (char.argmax(1) == c).float().mean(), (color.argmax(1) == s).float().mean()


def _diagnostics(model, val, batch_size, probe_per_cell):
    x, c, s = val
    fit, score = _split(c, s, probe_per_cell)
    n = len(score) // (N_C * N_S)
    fit_y = torch.cat([F.one_hot(c[fit], N_C), F.one_hot(s[fit], N_S)], dim=1).double()
    c, s = c[score], s[score]
    stats = {"probe_n_fit": float(len(fit)), "probe_n_score": float(len(score))}
    z = {"zc": [], "zs": []}
    for ids in torch.cat([fit, score]).split(batch_size):
        out = model(x[ids])
        for name in z:
            z[name].append(out[name])
    for name, chunks in z.items():
        train, test = torch.cat(chunks).chunk(2)
        stats["c_from_" + name], stats["s_from_" + name] = _readout(train, test, fit_y, c, s)
        z[name] = test

    # One RGB template per (color, character), fit only on disjoint pages.
    bank = x[fit].float().reshape(N_S, n, N_C, -1).mean(1).flatten(0, 1)
    norms = bank.square().sum(1)
    index = torch.arange(len(score), device=x.device)
    r = index // N_C % n
    # At n=32, cover all 4 opposite-parity colors x 8 opposite-parity
    # characters once per target. Both donor maps are permutations.
    a = (((s + 1 + 2 * (r // 8)) % N_S) * n + r) * N_C + c
    b = (s * n + r) * N_C + (c + 1 + 2 * (r % 8)) % N_C
    for mode in ("real", "self", "swap"):
        distances = []
        for i in index.split(batch_size):
            if mode == "real":
                image = x[score[i]]
            elif mode == "self":
                image = model.decode(z["zc"][i], z["zs"][i])
            else:
                image = model.decode(z["zc"][a[i]], z["zs"][b[i]])
            distances.append(norms - 2 * (image.float().flatten(1) @ bank.T))
        distances = torch.cat(distances)
        if not torch.isfinite(distances).all():
            raise FloatingPointError(f"Non-finite {mode} template distances")
        pred = distances.argmin(1)
        pc, ps = pred % N_C, pred // N_C
        stats[mode + "_char"] = (pc == c).float().mean()
        stats[mode + "_color"] = (ps == s).float().mean()
        stats[mode + "_joint"] = ((pc == c) & (ps == s)).float().mean()
        if mode == "swap":
            stats["swap_char_from_style_donor"] = (pc == c[b]).float().mean()
            stats["swap_color_from_content_donor"] = (ps == s[a]).float().mean()
    return stats


@torch.no_grad()
def evaluate(model, val, arm, batch_size=512, probe_per_cell=32):
    """Return full validation objectives and fixed-subset diagnostics."""
    x, c, s = val
    modes = [(m, m.training) for m in model.modules()]
    devices = [x.device] if x.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        try:
            model.eval()
            names = ("loss", "recon", "supervised", "acc")
            totals = torch.zeros(len(names), device=x.device, dtype=torch.float64)
            for xb, cb, sb in zip(*(v.split(batch_size) for v in (x, c, s))):
                output = objective(model(xb), xb, cb, sb, arm)
                totals += len(xb) * torch.stack([output[k] for k in names]).double()
            stats = dict(zip(names, (totals / len(x)).tolist()))
            stats.update(_diagnostics(model, val, batch_size, probe_per_cell))
            result = {k: float(v) for k, v in stats.items()}
            if not all(map(math.isfinite, result.values())):
                raise FloatingPointError("Non-finite source validation metrics")
            return result
        finally:
            for module, training in modes:
                module.training = training
