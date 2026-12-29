"""New glyphs on source colors, paired with transfer_data.load_transfer."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .transfer_data import C_LIST, S_LIST, SOURCE_SHA256, _index, _read


SYMBOLS = "ABCDEF"  # Target-local 0..5. Lowercase a..f are source characters.
COUNTS = {"train": 256, "val": 64, "test": 256}
MANIFEST_SHA256 = "06bf82da2c8b09365c311c88a364e78e4946fc4826cef8faebeda0d053f7be7e"


def newchar_mask(name):
    """Rows A..F, columns in original S_LIST order. True selects a training cell."""
    checker = np.indices((6, 8)).sum(axis=0) % 2 == 0
    if name == "checker":
        m = checker
    elif name == "reverse":
        m = ~checker
    elif name == "balanced":
        # Fixed before training, chosen by degree and parity alone. The 3-by-4
        # degrees allow disconnection only as two complete blocks (two row types).
        m = np.array([[int(x) for x in row] for row in (
            "00111001", "00001111", "11000011", "01011010", "10110100", "11100100",
        )], dtype=bool)
        if (not np.all(m[:, ::2].sum(1) == 2)
                or not np.all(np.isin(m[::2].sum(0), [1, 2]))
                or len(np.unique(m, axis=0)) != 6 or len(np.unique(m.T, axis=0)) != 8):
            raise ValueError("Disconnected or parity-confounded A-F support")
    else:
        raise ValueError(f"Unknown A-F support: {name}")
    if not (np.all(m.sum(0) == 3) and np.all(m.sum(1) == 4)):
        raise ValueError("Unbalanced A-F support")
    return torch.from_numpy(m)


def _target_index(root, audit):
    data = (root / "manifest.json").read_bytes()
    if sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"Unexpected A-F manifest: {root}")
    spec = json.loads(data)
    expected = dict(dataset=root.name, renderer_version=2, source_manifest_sha256=SOURCE_SHA256,
                    alphabet=SYMBOLS, old_alphabet="".join(C_LIST), styles=S_LIST,
                    pages_per_style=COUNTS, page_size=[192, 48], fragment_size=[32, 48])
    if any(spec.get(key) != value for key, value in expected.items()):
        raise ValueError("Incompatible A-F dataset or style order")
    entries = spec["entries"]
    if Counter((e["split"], e["style"]) for e in entries) != {
            (split, s): n for split, n in COUNTS.items() for s in S_LIST}:
        raise ValueError("Unbalanced A-F pages")
    if (len({(e["text"], e["style"]) for e in entries}) != len(entries)
            or len({e["sha256"] for e in entries}) != len(entries)):
        raise ValueError("Repeated A-F pages within or across splits")
    audit[root.name] = dict(root=str(root.resolve()), manifest_sha256=MANIFEST_SHA256,
                            style_ids=S_LIST, alphabet=SYMBOLS, pages={})
    return {split: sorted((e for e in entries if e["split"] == split), key=lambda e: e["path"])
            for split in COUNTS}


def _target_read(root, entries, audit, mask=None):
    split = entries[0]["split"]
    if (split == "train") != (mask is not None):
        raise ValueError("Only A-F train pages must be filtered by the visibility mask")
    records = audit[root.name]["pages"][split] = []
    selected = np.ones((6, 8), dtype=bool) if mask is None else mask
    x = np.empty((len(entries), 6 if mask is None else 3, 3, 48, 32), dtype=np.uint8)
    c = np.empty(x.shape[:2], dtype=np.int64)
    s = np.empty_like(c)
    for i, e in enumerate(entries):
        text, style = e["text"], e["style"]
        if sorted(text) != list(SYMBOLS) or e["path"] != f"{split}/{text}_{style}.png":
            raise ValueError(f"Bad A-F page: {e['path']}")
        path = root / e["path"]
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != e["sha256"]:
            raise ValueError(f"Changed A-F page: {path}")
        sid = S_LIST.index(style)
        c[i], s[i] = np.flatnonzero(selected[:, sid]), sid
        columns = [text.index(SYMBOLS[k]) for k in c[i]]
        with Image.open(BytesIO(raw)) as image:
            if image.mode != "RGB" or image.size != (192, 48):
                raise ValueError(f"Invalid A-F image: {path}")
            crops = np.asarray(image).reshape(48, 6, 32, 3).transpose(1, 3, 0, 2)
            x[i] = crops[columns]
        records.append({"path": e["path"], "sha256": e["sha256"]})
    counts = np.bincount((8 * c + s).ravel(), minlength=48).reshape(6, 8)
    if not np.array_equal(counts, selected * COUNTS[split]):
        raise ValueError(f"A-F cell count mismatch in {split}")
    pixels = torch.from_numpy(x).flatten(0, 1).float().div_(127.5).sub_(1.)
    return pixels, torch.from_numpy(c.ravel()), torch.from_numpy(s.ravel())


def load_newchar(name):
    """6,144 IID training crops from 24 cells. The model never sees a complete page."""
    mask = newchar_mask(name)
    audit = dict(support=name, mask=mask.tolist(), mask_sha256=sha256(mask.numpy().tobytes()).hexdigest(),
                 order="Lexical page paths, then ascending local IDs A-F filtered by source color.",
                 train_cells=mask.nonzero().tolist(), held_cells=(~mask).nonzero().tolist(),
                 images_per_visible_cell=COUNTS["train"], source_pages_per_style_per_split=32)
    old, new = Path("../data/HexDigitsV2"), Path("../data/HexDigitsV2NewContent")
    source = _index(old, S_LIST, {"train": 10000, "val": 1250, "test": 1250}, audit)
    target = _target_index(new, audit)
    train, _, _ = _target_read(new, target["train"], audit, mask.numpy())
    order = [audit[new.name]["pages"]["train"], S_LIST, audit["mask"], audit["order"]]
    audit["train_order_sha256"] = sha256(json.dumps(order, sort_keys=True).encode()).hexdigest()
    fit = _target_read(new, target["val"], audit)
    return {
        "train": train, "visible_val": fit[0][mask[fit[1], fit[2]]],
        "new_fit": fit, "new_score": _target_read(new, target["test"], audit),
        "old_fit": _read(old, source["val"], S_LIST, audit, sample=32),
        "old_score": _read(old, source["test"], S_LIST, audit, sample=32),
        "mask": mask, "manifest": audit,
    }
