"""IBI-T1. Each allocation runs independent transfers from one pinned snapshot."""
import argparse
import json
import os
from pathlib import Path
import socket
import tempfile

import torch
import yaml

from . import transfer
from .next_batch import BASE, ARMS, source_name, transfer_config
from .train import sha, state_hash

SPEC = BASE / "ages.yaml"
STEPS = (0, 250, 1250, 2500, 12500, 50000, 125000, 250000)
PREFIX = "20261229__IBI-R18-AGE-"


def config(spec, age, arm, seed, direction):
    cfg = transfer_config(arm, seed, "standard")
    pin = spec["pins"][source_name(arm, seed)][age]
    cfg["sources"][arm]["sha256"] = pin
    cfg.update(direction=direction, age=age, setting=spec["setting"])
    return cfg


def matrix(spec):
    for age in spec["order"]:
        for seed in (1, 2, 3):
            for arm in (ARMS if age else ARMS[:1]):
                label = arm[0].upper() if age else "R"
                bundle = f"{PREFIX}{label}-T{age}-S{seed}"
                runs = []
                for split in ("balanced", "checker", "reverse"):
                    for d in ("char", "color"):
                        if d == "color" and age == STEPS[-1]:
                            continue  # Already measured, including terminal BN controls.
                        name = f"{bundle}-{d.upper()}-{split.upper()}"
                        runs.append((name, config(spec, age, arm, seed, d), arm, split))
                yield bundle, runs


def preflight(spec, tmp):
    # Check all 48 source files, not just the two smoke initializations.
    for seed in (1, 2, 3):
        for age in STEPS:
            refs = []
            for arm in ARMS:
                model, pairing = transfer.source(config(spec, age, arm, seed, "char"), arm)
                refs.append((pairing, state_hash(model) if age == 0 else None))
                del model
            if refs[0] != refs[1]:
                raise ValueError(f"Unpaired sources S{seed} T{age}")
        print(f"S{seed} paired, step-zero weights identical, 16 digests matched", flush=True)
    for age, arm, direction, split in [(250, "entangled", "char", "balanced"),
                                       (0, "factorized", "color", "balanced")]:
        cfg = config(spec, age, arm, 1, direction)
        root = tmp / direction
        transfer.run(cfg, root, arm, split, smoke=True)
        read = lambda key: json.loads((root / (key + ".json")).read_text())
        target = "color" if direction == "char" else "character"
        if read("launch")["probe_target"] != target or read("complete")["step"] != 2:
            raise ValueError("Incomplete probe assignment or smoke")
        for stage in ("source_recalibrated", "final_recalibrated"):
            row = read("terminal_calibration")[stage]
            print(direction, stage, target, "real joint", row["held_real_joint"],
                  "probe", row["held_probe"], "swap", row["held_swap_joint"], flush=True)
    print("R18 bidirectional age preflight passed", flush=True)


def main():
    if socket.gethostname().startswith("lo-") or not os.getenv("SLURM_JOB_ID"):
        raise SystemExit("Slurm compute allocation required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=SPEC)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--name")
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    spec = yaml.safe_load(SPEC.read_text())
    if (args.config != SPEC or tuple(sorted(spec["order"])) != STEPS
            or spec["template_sha256"] != sha(BASE / "transfer_s0.yaml")
            or spec["color_sha256"] != sha("../data/HexDigitsV2OODColors/manifest.json")):
        raise ValueError("Changed age specification, transfer settings, or data")
    groups = dict(matrix(spec))
    if len(groups) != 45 or len({r[0] for runs in groups.values() for r in runs}) != 252:
        raise ValueError("Incomplete matrix")
    if args.smoke:
        with tempfile.TemporaryDirectory(dir="logs", prefix="smoke-r18-ages-") as tmp:
            preflight(spec, Path(tmp))
        return
    runs = groups[args.name]
    if any((Path("logs") / name).exists() for name, *_ in runs):
        raise FileExistsError("Check existing bundle outputs first")
    for name, cfg, arm, split in runs:
        print(f"begin {name}", flush=True)
        transfer.run(cfg, Path("logs") / name, arm, split)
        print(f"finished {name}", flush=True)


if __name__ == "__main__":
    main()
