"""One pass over HexDigitsV2 pages to build a deterministic host cache."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from dataloader.hex_digits_dataloader import HexDigitsDataset


class _RawPages(HexDigitsDataset):
    """Reuse the source manifest and split checks, retaining raw bytes for training."""

    def __getitem__(self, index):
        path = Path(self.png_paths[index])
        text, style = path.stem.rsplit("_", 1)
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (512, 48):
                raise ValueError(f"Invalid HexDigitsV2 page: {path}")
            pixels = torch.from_numpy(np.array(image))
        glyphs = pixels.reshape(48, 16, 32, 3).permute(1, 3, 0, 2)
        return glyphs, torch.tensor([int(ch, 16) for ch in text]), self.s_list.index(style)


def load_split(path, *, max_pages=None, workers=4, uint8=False):
    """Return contiguous (N,3,48,32) pixels, content IDs and style IDs.

    Pages are sorted by filename. The 16 glyphs of each page stay adjacent
    and in left-to-right order. uint8=True keeps the training cache at
    5.49 GiB. Convert sampled batches with x.float().div_(127.5).sub_(1.).
    """
    pages = _RawPages(path)
    pages.png_paths.sort()
    if max_pages is not None:
        if max_pages <= 0 or max_pages % len(pages.s_list) or max_pages > len(pages):
            raise ValueError("max_pages must be a positive multiple of 8 within the split")
        remaining = {s: max_pages // len(pages.s_list) for s in pages.s_list}
        selected = []
        for filename in pages.png_paths:
            style = Path(filename).stem.rsplit("_", 1)[1]
            if remaining[style]:
                selected.append(filename)
                remaining[style] -= 1
                if len(selected) == max_pages:
                    break
        pages.png_paths = selected

    n = 16 * len(pages)
    x = torch.empty((n, 3, 48, 32), dtype=torch.uint8 if uint8 else torch.float32)
    c = torch.empty(n, dtype=torch.long)
    s = torch.empty_like(c)
    start = 0
    # Keep worker seed consumption independent of model initialization.
    loader = DataLoader(pages, batch_size=32, shuffle=False, num_workers=workers,
                        generator=torch.Generator().manual_seed(0))
    for pixels, labels, styles in loader:
        stop = start + labels.numel()
        x[start:stop].copy_(pixels.flatten(0, 1))
        if not uint8:
            x[start:stop].div_(127.5).sub_(1.)
        c[start:stop].copy_(labels.flatten())
        s[start:stop].view(-1, 16).copy_(styles[:, None])
        start = stop
    if start != n:
        raise RuntimeError("Incomplete HexDigitsV2 cache")
    return x, c, s
