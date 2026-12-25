"""Reproduce IBI-T1 final swaps and export unscaled examples on a Slurm GPU.

Run from the project root with python -m ibi_resnet.export_swap_examples.
The first eight examples per mask are sampled independently of model output.
Additional rows deliberately illustrate contrasting F/E outcomes.
"""
import hashlib
import json
import os
from pathlib import Path
import socket

import numpy as np
from PIL import Image
import torch

from .model import ResNetAE
from .transfer_data import NEW, load_transfer
from .transfer_eval import _accuracy, _cells, _classify, _donors, _encode, _templates


ARMS = ("factorized", "entangled", "content", "joint")
SPLITS = ("checker", "reverse", "balanced")


def load_final(split, arm, manifest):
    root = Path("logs") / f"20261225__IBI-R18-FT-{arm.upper()}-{split.upper()}-S0"

    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    index, launch, done = map(read, ("checkpoint_index", "launch", "complete"))
    record, = (r for r in index["records"] if r["file"] == "current.pt")
    if (not index["completed"] or launch["smoke"] or launch["steps"] != 10000
            or any(r["run"] != root.name for r in (index, launch, done))
            or launch["arm"] != arm or launch["split"] != split
            or any(r["step"] != 10000 for r in (done, done["final"], record))
            or read("data_manifest") != manifest):
        raise ValueError(f"Incompatible run/data: {root}")

    path = root / record["file"]
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"Checkpoint digest changed: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if (ckpt["step"] != 10000 or ckpt["run"] != root.name or ckpt["arm"] != arm
            or ckpt["split"] != split or ckpt["config"]["seed"] != 0
            or ckpt["config"]["age"] != 250000 or ckpt["draw_sha256"] != launch["draw_sha256"]):
        raise ValueError(f"Unexpected final checkpoint: {path}")
    model = ResNetAE()
    del model.content_head, model.style_head, model.joint_head
    model.load_state_dict(ckpt["model"], strict=True)
    run = dict(run=root.name, job=str(launch["job"]), sha256=record["sha256"],
               source=launch["source"], step=ckpt["step"])
    return model.to("cuda", memory_format=torch.channels_last).eval(), run, done["final"]


def rgb(images):
    return (images.float().add(1).mul(127.5).round().clamp(0, 255).byte()
            .permute(0, 2, 3, 1).contiguous())


def replay(model, score, bank, a, b, held, saved):
    x, c, s = score
    zc, zs = _encode(model, x).chunk(2, dim=1)
    predictions, pixels, valid = [], [], []
    for ai, bi in zip(a.split(512), b.split(512)):
        out = model.decode(zc[ai], zs[bi])
        valid.append(torch.isfinite(out).all())
        predictions.append(_classify(bank, out))  # Classify floats before RGB quantization.
        pixels.append(rgb(out))
    if not torch.stack(valid).all():
        raise FloatingPointError("Invalid swap output")
    pred = torch.cat(predictions)
    metrics = _accuracy(pred, c[held], s[held], "held_swap")
    metrics["held_swap_char_from_style_donor"] = (pred // 8 == c[b]).float().mean()
    metrics["held_swap_color_from_content_donor"] = (pred % 8 == s[a]).float().mean()
    metrics = {k: v.item() for k, v in metrics.items()}
    for key, value in metrics.items():
        if value != saved[key]:
            raise ValueError(f"{key} replay {value} != recorded {saved[key]}")
    return pred.cpu().numpy(), torch.cat(pixels).cpu().numpy(), metrics


def fixed_rows(colors):
    rng = np.random.default_rng(0)
    return [(int(rng.choice(np.flatnonzero(colors == i))), "fixed") for i in range(8)]


def contrasts(rows, target, pred):
    rng = np.random.default_rng(1)
    f, e = (pred[arm] == target for arm in ARMS[:2])
    groups = {"both": f & e, "factorized_only": f & ~e,
              "entangled_only": ~f & e, "neither": ~f & ~e}
    counts = {name: int(mask.sum()) for name, mask in groups.items()}
    for name, mask in groups.items():
        mask[[i for i, _ in rows]] = False
        if mask.any():
            rows.append((int(rng.choice(np.flatnonzero(mask))), name))
    return counts


def save(root, name, pixels, label):
    if pixels.shape != (48, 32, 3) or pixels.dtype != np.uint8:
        raise ValueError("Expected 32 x 48 RGB")
    path = root / f"{name}.png"
    with path.open("xb") as f:
        Image.fromarray(pixels).save(f, format="PNG")
    return dict(file=path.name, char=format(int(label) // 8, "x"), color=NEW[int(label) % 8])


@torch.no_grad()
def export_split(root, split):
    data = load_transfer(split)

    def to_gpu(part):
        x, c, s = data[part]
        return x.to("cuda", memory_format=torch.channels_last), c.cuda(), s.cuda()

    bank = _templates(to_gpu("new_fit"))
    score = to_gpu("new_score")
    x, c, s = score
    mask = data["mask"].cuda()
    cells = _cells(score)
    a, b = _donors(cells, mask)
    held = cells[~mask].flatten()
    if (len(held) != 16384 or not torch.equal(c[a], c[held])
            or not torch.equal(s[b], s[held])):
        raise ValueError("Unexpected swap pairs")
    labels = (8 * c + s).cpu().numpy()
    target = labels[held.cpu().numpy()]
    rows = fixed_rows(target % 8)
    runs, pred, pixels = {}, {}, {}
    for arm in ARMS:
        model, run, saved = load_final(split, arm, data["manifest"])
        pred[arm], pixels[arm], run["metrics"] = replay(model, score, bank, a, b, held, saved)
        runs[arm] = run
        print("Verified", run["run"], run["metrics"], flush=True)
        del model
    counts = contrasts(rows, target, pred)
    examples = []
    for i, selection in rows:
        uid = f"{split}-{i:05d}"
        row = dict(id=uid, row=i, selection=selection, outputs={})
        for name, ids in (("a", a), ("b", b), ("target", held)):
            idx = int(ids[i])
            image = rgb(x[idx:idx + 1])[0].cpu().numpy()
            row[name] = dict(save(root, f"{uid}-{name}", image, labels[idx]), index=idx)
        for arm in ARMS:
            p, t = int(pred[arm][i]), int(target[i])
            row["outputs"][arm] = dict(save(root, f"{uid}-{arm}", pixels[arm][i], p),
                                       correct=p == t, char_ok=p // 8 == t // 8,
                                       color_ok=p % 8 == t % 8)
        examples.append(row)
    return dict(n=len(held), runs=runs, counts=counts, examples=examples)


def main():
    job = os.getenv("SLURM_JOB_ID")
    if socket.gethostname().startswith("lo-") or not job or not torch.cuda.is_available():
        raise SystemExit("Requires a Slurm GPU compute allocation")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    root = Path("logs") / f"IBI-R18-SWAPS-{job}"
    root.mkdir(exist_ok=False)
    result = dict(job=job, arms=ARMS, colors=NEW,
                  splits={split: export_split(root, split) for split in SPLITS})
    with (root / "manifest.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Exported", root / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
