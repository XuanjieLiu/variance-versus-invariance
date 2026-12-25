"""Audited, single-glyph support for the 12 HexDigitsV2 transfer arms."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from dataloader.hex_digits_dataloader import C_LIST, S_LIST


SOURCE_SHA256 = "120228b3129feddde5c9d64b0cff06a293bceb163d385ae5ce03bf2c8947254c"
# V5 numbers new colors alphabetically, independently of their generation order.
NEW = ["cyan", "gold", "gray", "lime", "magenta", "peru", "pink", "salmon"]


def _balanced(checker):
    """Seeded edge switches preserve both margins. Do not use image metrics."""
    rng = np.random.default_rng(0)
    m = checker.copy()
    for step in range(10000):
        i, j = rng.choice(16, 2, replace=False)
        left = np.flatnonzero(m[i] & ~m[j])
        right = np.flatnonzero(m[j] & ~m[i])
        if not len(left):
            continue
        block = np.ix_([i, j], [rng.choice(left), rng.choice(right)])
        m[block] = ~m[block]
        if step < 1024 or (m & checker).sum() != 32:
            continue
        # Both parities occur for every character and every color. A disconnected
        # (4,8)-regular graph here must be two complete 8x4 blocks, hence two rows.
        if (np.all((m[:, ::2].sum(1) > 0) & (m[:, ::2].sum(1) < 4))
                and np.all((m[::2].sum(0) > 0) & (m[::2].sum(0) < 8))
                and len(np.unique(m, axis=0)) > 2):
            return m
    raise RuntimeError("Failed to construct balanced support")


def make_mask(name):
    """Return [character, sorted OOD color], True for visible cells."""
    checker = np.indices((16, 8)).sum(axis=0) % 2 == 0
    if name == "checker":
        m = checker
    elif name == "reverse":
        m = ~checker
    elif name == "balanced":
        m = _balanced(checker)
    else:
        raise ValueError(f"Unknown transfer support: {name}")
    if not (np.all(m.sum(0) == 8) and np.all(m.sum(1) == 4)):
        raise ValueError("Unbalanced character/color support")
    return torch.from_numpy(m)


def _index(root, styles, counts, audit):
    data = (root / "manifest.json").read_bytes()
    digest = sha256(data).hexdigest()
    if root.name == "HexDigitsV2" and digest != SOURCE_SHA256:
        raise ValueError("Source identity differs from pretraining")
    manifest = json.loads(data)
    if (manifest["dataset"] != root.name or manifest["renderer_version"] != 2
            or manifest["alphabet"] != "".join(C_LIST) or manifest["pages_per_style"] != counts
            or sorted(manifest["styles"]) != sorted(styles)):
        raise ValueError(f"Unexpected HexDigits manifest: {root}")
    audit[root.name] = {"root": str(root.resolve()), "manifest_sha256": digest,
                        "style_ids": styles, "pages": {}}
    entries = manifest["entries"]
    if Counter((e["split"], e["style"]) for e in entries) != {
            (split, s): n for split, n in counts.items() for s in styles}:
        raise ValueError(f"Unbalanced manifest: {root}")
    if (len({(e["text"], e["style"]) for e in entries}) != len(entries)
            or len({e["sha256"] for e in entries}) != len(entries)):
        raise ValueError(f"Repeated pages across or within splits: {root}")
    return {split: sorted((e for e in entries if e["split"] == split), key=lambda e: e["path"])
            for split in counts if split != "train"}


def _read(root, entries, styles, audit, *, mask=None, sample=None):
    """Decode once per page. For adapt, copy only the eligible eight crops."""
    if sample is not None:
        rng = np.random.default_rng(0)
        keep = set()
        for style in styles:
            ids = [i for i, e in enumerate(entries) if e["style"] == style]
            keep.update(rng.choice(ids, sample, replace=False))
        entries = [e for i, e in enumerate(entries) if i in keep]
    split = entries[0]["split"]
    records = audit[root.name]["pages"][split] = []
    width = 16 if mask is None else 8
    x = np.empty((len(entries), width, 3, 48, 32), dtype=np.uint8)
    c = np.empty((len(entries), width), dtype=np.int64)
    s = np.empty_like(c)
    for i, e in enumerate(entries):
        text, style = e["text"], e["style"]
        if (sorted(text) != C_LIST or e["path"] != f"{split}/{text}_{style}.png"):
            raise ValueError(f"Bad page record: {e['path']}")
        path = root / e["path"]
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != e["sha256"]:
            raise ValueError(f"Changed page: {path}")
        sid = styles.index(style)
        c[i] = np.arange(16) if mask is None else np.flatnonzero(mask[:, sid])
        s[i] = sid
        columns = [text.index(C_LIST[k]) for k in c[i]]
        with Image.open(BytesIO(raw)) as image:
            if image.mode != "RGB" or image.size != (512, 48):
                raise ValueError(f"Invalid page: {path}")
            crops = np.asarray(image).reshape(48, 16, 32, 3).transpose(1, 3, 0, 2)
            x[i] = crops[columns]
        records.append({"path": e["path"], "sha256": e["sha256"]})
    expected = np.ones((16, 8), dtype=np.int64) if mask is None else mask
    counts = np.bincount((8 * c + s).ravel(), minlength=128).reshape(16, 8)
    if not np.array_equal(counts, expected * (len(entries) // 8)):
        raise ValueError(f"Cell count mismatch in {root}/{split}")
    pixels = torch.from_numpy(x).flatten(0, 1).float().div_(127.5).sub_(1.)
    return pixels, torch.from_numpy(c.ravel()), torch.from_numpy(s.ravel())


def load_transfer(name):
    """Only train and visible_val feed optimization and selection, respectively."""
    mask = make_mask(name)
    audit = {"support": name, "mask": mask.tolist(),
             "mask_sha256": sha256(mask.numpy().tobytes()).hexdigest(),
             "order": "Listed pages in lexical order, then ascending hexadecimal ID. "
                      "Adapt uses only the mask's true entries for each page color.",
             "train_cells": mask.nonzero().tolist(), "held_cells": (~mask).nonzero().tolist(),
             "images_per_visible_cell": 256, "source_pages_per_style_per_split": 32}
    old, new = Path("../data/HexDigitsV2"), Path("../data/HexDigitsV2OODColors")
    source = _index(old, S_LIST, {"train": 10000, "val": 1250, "test": 1250}, audit)
    ood = _index(new, NEW, {"adapt": 256, "val": 64, "test": 256}, audit)
    train, _, _ = _read(new, ood["adapt"], NEW, audit, mask=mask.numpy())
    order = [audit[new.name]["pages"]["adapt"], NEW, audit["mask"], audit["order"]]
    audit["train_order_sha256"] = sha256(json.dumps(order, sort_keys=True).encode()).hexdigest()
    fit = _read(new, ood["val"], NEW, audit)
    return {
        "train": train, "visible_val": fit[0][mask[fit[1], fit[2]]],
        "new_fit": fit, "new_score": _read(new, ood["test"], NEW, audit),
        "old_fit": _read(old, source["val"], S_LIST, audit, sample=32),
        "old_score": _read(old, source["test"], S_LIST, audit, sample=32),
        "mask": mask, "manifest": audit,
    }
