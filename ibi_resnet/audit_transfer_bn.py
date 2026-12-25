"""Post hoc scoring only: give the source and final weights the same BN history."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import socket

import torch
import yaml

from .train import atomic, sha
from .transfer import images, recon, source, val_loss
from .transfer_data import load_transfer
from .transfer_eval import Evaluator


def copy_stats(origin, target):
    buffers = dict(target.named_buffers())
    for key, t in origin.named_buffers():
        if not key.endswith(("running_mean", "running_var", "num_batches_tracked")):
            raise ValueError(f"Unexpected buffer {key}")
        buffers[key].copy_(t)


@torch.no_grad()
def score(cfg, data, split, arm, out):
    run = f"20261225__IBI-R18-FT-{arm.upper()}-{split.upper()}-S0"
    root = Path("logs") / run
    read = lambda name: json.loads((root / name).read_text())
    meta, done = read("launch.json"), read("complete.json")
    if (meta["source"] != cfg["sources"][arm] or done["step"] != 10000
            or meta["split"] != split or meta["arm"] != arm
            or read("data_manifest.json") != data["manifest"]):
        raise ValueError(f"Metadata mismatch {run}")
    for rec in read("checkpoint_index.json")["records"]:
        if sha(root / rec["file"]) != rec["sha256"]:
            raise ValueError(f"Weight checksum mismatch {run}")
    train = images(data["train"])
    order = torch.randint(len(train), (cfg["steps"], cfg["batch"]),
                          generator=torch.Generator().manual_seed(cfg["seed"]))
    if meta["draw_sha256"] != hashlib.sha256(order.numpy().tobytes()).hexdigest():
        raise ValueError(f"Draw mismatch {run}")
    tail = order[-256:].cuda()
    src, _ = source(cfg, arm)
    end = copy.deepcopy(src)
    cp = torch.load(root / "current.pt", map_location="cpu", weights_only=True)
    if cp["step"] != done["step"] or cp["run"] != run or cp["config"] != cfg:
        raise ValueError(f"Wrong checkpoint {run}")
    end.load_state_dict(cp["model"], strict=True)
    del cp
    sets = [tuple(map(images, data[k])) for k in ("old_fit", "old_score", "new_fit", "new_score")]
    visible = images(data["visible_val"])
    ev = Evaluator(src, *sets, data["mask"])
    ev.probes = torch.load(root / "probes.pt", map_location="cuda", weights_only=True)

    def evaluate(model):
        return dict(val_visible_mse=val_loss(model, visible), **ev.evaluate(model))

    original = evaluate(end)
    error = max(abs(v - done["final"][k]) for k, v in original.items())
    if error > .002:
        raise ValueError(f"Endpoint reproduction drift {run}: {error}")
    copy_stats(src, end)
    for model in (src, end):
        bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        if not bns or not all(b.track_running_stats and b.momentum == .1 for b in bns):
            raise ValueError("Tail approximation assumes fixed BN momentum 0.1")
        model.train()
        for ids in tail:
            recon(model, train.index_select(0, ids))
    source_cal = evaluate(src)
    final_cal = evaluate(end)
    # Intentionally mismatched activations. Sensitivity check only.
    copy_stats(src, end)
    shared = evaluate(end)
    record = dict(run=run, source_job=meta["job"], eval_job=os.environ["SLURM_JOB_ID"],
                  code=os.environ["IBI_GIT"], node=socket.gethostname(),
                  first_batch=9745, last_batch=10000, momentum=.1, bn_layers=len(bns),
                  draw_sha256=meta["draw_sha256"], max_original_abs_error=error,
                  source_recalibrated=source_cal, final_recalibrated=final_cal,
                  final_with_source_calibrated_buffers=shared)
    atomic(out / (run + ".json"), record)
    print(run, "swap", source_cal["held_swap_joint"], final_cal["held_swap_joint"],
          "probe", source_cal["held_probe"], final_cal["held_probe"], flush=True)


def main():
    if socket.gethostname().startswith("lo-") or not os.getenv("SLURM_JOB_ID"):
        raise SystemExit("Use srun on a GPU worker")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", choices=("primary", "secondary"), required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = yaml.safe_load(Path("configs/hex/resnet18/transfer_s0.yaml").read_bytes())
    out = Path("logs") / ("20261225__IBI-R18-FT-BN-AUDIT-" + os.environ["SLURM_JOB_ID"])
    out.mkdir(exist_ok=False)
    arms = ("factorized", "entangled") if args.pair == "primary" else ("content", "joint")
    print(out, arms, flush=True)
    for split in cfg["splits"]:
        data = load_transfer(split)
        for arm in arms:
            score(cfg, data, split, arm, out)
        del data
    print("Verified six pairs of source and endpoint states", flush=True)


if __name__ == "__main__":
    main()
