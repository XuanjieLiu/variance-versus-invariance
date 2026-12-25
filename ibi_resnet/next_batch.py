"""Paired source replicas and BN controls. Only run inside a GPU allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile

import torch
import yaml

from . import train, transfer


BASE = Path("configs/hex/resnet18")
PREFIX = "20261225__IBI-R18-"
ARMS = ("factorized", "entangled")
VARIANTS = ("stats", "affine", "both")


def source_name(arm, seed):
    return f"{PREFIX}HEX-{arm.upper()}-S{seed}"


def source_config(arm, seed):
    cfg = yaml.safe_load((BASE / f"{arm}_s0.yaml").read_text())
    if (cfg["arm"], cfg["seed"], cfg["epochs"], cfg["snapshot_steps"][-1]) != (arm, 0, 100, 250000):
        raise ValueError("Unexpected source template")
    # Keep pairing within a seed but do not shift the seed-0 permutation stream by one epoch.
    cfg.update(seed=seed, order_seed=1000 * seed)
    return cfg


def transfer_config(arm, seed, variant):
    cfg = yaml.safe_load((BASE / "transfer_s0.yaml").read_text())
    if (cfg["seed"], cfg["age"], cfg["steps"], cfg["batch"]) != (0, 250000, 10000, 510):
        raise ValueError("Unexpected transfer template")
    source = cfg["sources"][arm] if seed == 0 else dict(run=source_name(arm, seed), sha256=None)
    cfg.update(source_seed=seed, variant=variant, old_recalibrate=True, sources={arm: source})
    return cfg


def matrix():
    for seed in range(4):
        for arm in ARMS:
            if seed:
                yield source_name(arm, seed), (BASE / f"{arm}_s0.yaml", arm, seed, None, None)
            for variant in (("standard",) if seed else VARIANTS):
                for split in ("checker", "reverse", "balanced"):
                    name = f"{PREFIX}FT-{arm.upper()}-{split.upper()}-{variant.upper()}-S{seed}"
                    yield name, (BASE / "transfer_s0.yaml", arm, seed, split, variant)


def run_source(root, arm, seed, smoke=False):
    cfg = source_config(arm, seed)
    device = torch.device("cuda")
    data, val = train.cache(cfg, device, smoke=smoke)
    train.train_run(cfg, root, data, val, device, smoke=smoke)


def preflight(tmp):
    paired = []
    for arm in ARMS:
        root = tmp / arm
        run_source(root, arm, 1, smoke=True)
        launch = json.loads((root / "launch.json").read_text())
        orders = json.loads((root / "orders.json").read_text())
        perm = torch.randperm(launch["train_items"], generator=torch.Generator().manual_seed(1000))
        if launch["seed"] != 1 or orders["0"] != hashlib.sha256(perm.numpy().tobytes()).hexdigest():
            raise ValueError("Replica seed or sample order override missing")
        paired.append((launch["initial_model_sha256"], orders))
    if paired[0] != paired[1]:
        raise ValueError("Unpaired initial weights or sample orders")
    # The new source snapshots do not exist at submission time. Exercise all FT paths on seed 0.
    draws = set()
    for i, variant in enumerate((*VARIANTS, "standard")):
        arm = ARMS[i % 2]
        cfg = transfer_config(arm, 0, variant)
        root = tmp / variant
        transfer.run(cfg, root, arm, "checker", smoke=True)
        draws.add(json.loads((root / "launch.json").read_text())["draw_sha256"])
    if len(draws) != 1:
        raise ValueError("Unpaired transfer draws")
    print("All R18 next-batch preflights passed", flush=True)


def main():
    if socket.gethostname().startswith("lo-") or not os.getenv("SLURM_JOB_ID"):
        raise SystemExit("Slurm compute allocation required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--name")
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    if args.smoke:
        with tempfile.TemporaryDirectory(dir="logs", prefix="smoke-r18-next-") as tmp:
            preflight(Path(tmp))
        return
    runs = dict(matrix())
    if len(runs) != 42 or args.name not in runs:
        parser.error("Unknown R18 run")
    template, arm, seed, split, variant = runs[args.name]
    if args.config != template:
        parser.error("Wrong template for this run")
    root = Path("logs") / args.name
    if root.exists():
        raise FileExistsError(root)
    if split is None:
        run_source(root, arm, seed)
    else:
        transfer.run(transfer_config(arm, seed, variant), root, arm, split, smoke=False)


if __name__ == "__main__":
    main()
