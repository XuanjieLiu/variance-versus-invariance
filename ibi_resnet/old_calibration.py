"""Recover old-domain BN statistics on copies of completed transfers only."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile

import torch
import yaml

from .train import atomic, sha, state_hash
from .transfer_data import S_LIST, SOURCE_SHA256, _read, load_transfer, make_mask
from .transfer_eval import Evaluator


def old_pool(out, *, smoke=False):
    """Sample only from the verified source train partition, independent of FT."""
    from .transfer import images
    root = Path("../data/HexDigitsV2")
    raw = (root / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source identity differs from pretraining")
    entries = sorted((e for e in json.loads(raw)["entries"] if e["split"] == "train"),
                     key=lambda e: e["path"])
    audit = {root.name: dict(manifest_sha256=SOURCE_SHA256, pages={})}
    x, _, _ = _read(root, entries, S_LIST, audit, sample=128)
    if len(x) != 16384:
        raise ValueError("Wrong calibration pool size")
    order = torch.randint(len(x), (2 if smoke else 100, 510), generator=torch.Generator().manual_seed(0))
    meta = dict(calibration_seed=0, calibration_split="train", pages_per_style=128, batches=len(order), batch_size=510,
                draw_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest())
    atomic(out / "calibration_manifest.json", dict(**audit, **meta))
    return images(x), order.cuda(), meta


@torch.no_grad()
def calibrated_copy(model, x, order):
    from .transfer import recon
    clone = copy.deepcopy(model).requires_grad_(False).eval()
    bns = [m for m in clone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    if not bns or not all(m.track_running_stats and m.momentum == .1 for m in bns):
        raise ValueError("Expected BatchNorm2d with momentum 0.1")
    counts = torch.stack([m.num_batches_tracked for m in bns])
    for m in bns:
        m.train()
    for ids in order:
        recon(clone, x.index_select(0, ids))
    if not torch.equal(torch.stack([m.num_batches_tracked for m in bns]), counts + len(order)):
        raise ValueError("Incomplete BN recalibration")
    if not all(torch.equal(a, b) for a, b in zip(model.parameters(), clone.parameters())):
        raise ValueError("Recalibration modified parameters")
    return clone.eval()


@torch.no_grad()
def recover(model, pool, before, evaluate, **metadata):
    """Do not reset BN. Only update a detached copy from its actual endpoint."""
    x, order, meta = pool
    original = state_hash(model)
    after = evaluate(calibrated_copy(model, x, order))
    if state_hash(model) != original:
        raise RuntimeError("Recovery changed the live endpoint")
    return dict(**metadata, **meta, old_data="HexDigitsV2/train", momentum=.1,
                model_sha256=original, before=before, after=after)


@torch.no_grad()
def score(cfg, sets, manifest, split, arm, pool, out):
    from .transfer import source, val_loss
    run = f"20261225__IBI-R18-FT-{arm.upper()}-{split.upper()}-S0"
    root = Path("logs") / run
    read = lambda f: json.loads((root / f).read_text())
    launch, done, index = map(read, ("launch.json", "complete.json", "checkpoint_index.json"))
    saved = read("data_manifest.json")
    mask = make_mask(split)
    if (not index["completed"] or any(r["run"] != run for r in (launch, done, index))
            or launch["source"] != cfg["sources"][arm] or launch["smoke"]
            or launch["split"] != split or launch["arm"] != arm or done["step"] != cfg["steps"]
            or saved["mask"] != mask.tolist() or saved["support"] != split
            or any(saved[k] != manifest[k] for k in ("HexDigitsV2", "HexDigitsV2OODColors"))):
        raise ValueError(f"Metadata mismatch {run}")
    rec, = [r for r in index["records"] if r["file"] == "current.pt"]
    current = root / "current.pt"
    if (rec["step"] != cfg["steps"] or rec["bytes"] != current.stat().st_size
            or sha(current) != rec["sha256"]):
        raise ValueError(f"Endpoint checksum mismatch {run}")
    cp = torch.load(current, map_location="cpu", weights_only=True)
    if (cp["config"] != cfg or cp["step"] != cfg["steps"] or cp["run"] != run
            or cp["arm"] != arm or cp["split"] != split or cp["draw_sha256"] != launch["draw_sha256"]):
        raise ValueError(f"Wrong endpoint {run}")
    model, _ = source(cfg, arm)
    ev = Evaluator(model, *sets, mask)
    ev.probes = torch.load(root / "probes.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(cp["model"], strict=True)
    del cp
    val, c, s = sets[2]
    visible = val[mask.cuda()[c, s]]

    def evaluate(m):
        return dict(val_visible_mse=val_loss(m, visible), **ev.evaluate(m))

    before = evaluate(model)
    drift = max(abs(v - done["final"][k]) for k, v in before.items())
    if not drift <= .002:
        raise ValueError(f"Endpoint reproduction drift {run}: {drift}")
    result = recover(model, pool, before, evaluate, run=run, arm=arm, split=split,
                     step=cfg["steps"], source_job=launch["job"], eval_job=os.environ["SLURM_JOB_ID"],
                     code=os.environ["IBI_GIT"], checkpoint_sha256=rec["sha256"],
                     max_original_abs_error=drift)
    atomic(out / (run + ".json"), result)
    print(run, "old_probe", before["old_probe"], result["after"]["old_probe"],
          "held_swap_joint", before["held_swap_joint"], result["after"]["held_swap_joint"], flush=True)
    return run


def run_all(out, smoke):
    from .transfer import images
    cfg = yaml.safe_load(Path("configs/hex/resnet18/transfer_s0.yaml").read_bytes())
    data = load_transfer("checker")
    manifest = data.pop("manifest")
    sets = [tuple(map(images, data[k])) for k in ("old_fit", "old_score", "new_fit", "new_score")]
    del data
    pool = old_pool(out, smoke=smoke)
    runs = [score(cfg, sets, manifest, split, arm, pool, out)
            for split in cfg["splits"][:1 if smoke else 3] for arm in ("factorized", "entangled")]
    atomic(out / "complete.json", dict(runs=runs, smoke=smoke, job=os.environ["SLURM_JOB_ID"],
                                       git=os.environ["IBI_GIT"], host=socket.gethostname()))
    print(out, "verified", len(runs), flush=True)


def main():
    if socket.gethostname().startswith("lo-") or not os.getenv("SLURM_JOB_ID"):
        raise SystemExit("Use srun on a GPU worker")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="smoke-ibi-old-", dir="logs") as tmp:
            run_all(Path(tmp), True)
    else:
        out = Path("logs") / ("IBI-R18-OLD-BN-" + os.environ["SLURM_JOB_ID"])
        out.mkdir(exist_ok=False)
        run_all(out, False)


if __name__ == "__main__":
    main()
