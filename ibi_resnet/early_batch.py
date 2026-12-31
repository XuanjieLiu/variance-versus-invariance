"""Early bidirectional transfers plus separate retries of five epoch-50 allocations."""
import argparse
import json
import os
from pathlib import Path
import socket
import tempfile

import torch
import yaml

from . import age_batch, transfer
from .next_batch import ARMS, BASE
from .train import sha

SPEC = BASE / "early.yaml"
STEPS = (1, 10, 25, 50, 100)
RETRY = 125000


def matrix(early, late):
    # Use the exact AGE configs, directions and masks. Only run names change on retry.
    for tag, spec in (("EARLY", early), ("RETRY", dict(late, order=[RETRY]))):
        prefix = f"20261231__IBI-R18-{tag}-"
        for parent, runs in age_batch.matrix(spec):
            if tag == "RETRY" and parent == f"{age_batch.PREFIX}F-T{RETRY}-S1":
                continue  # All six children of this allocation already completed.
            name = parent.replace(age_batch.PREFIX, prefix, 1)
            yield name, [(child.replace(age_batch.PREFIX, prefix, 1), cfg, arm, split)
                         for child, cfg, arm, split in runs]


def preflight(early, late, tmp):
    for seed in (1, 2, 3):
        for age in (*STEPS, RETRY):
            refs = []
            for arm in ARMS:
                spec = late if age == RETRY else early
                cfg = age_batch.config(spec, age, arm, seed, "char")
                model, pairing = transfer.source(cfg, arm)
                refs.append(pairing)
                del model
            if refs[0] != refs[1]:
                raise ValueError(f"Unpaired sources S{seed} T{age}")
        print(f"S{seed} paired, 12 digests matched", flush=True)
    for arm, direction, target in (("entangled", "char", "color"),
                                   ("factorized", "color", "character")):
        cfg = age_batch.config(early, 1, arm, 1, direction)
        root = tmp / direction
        transfer.run(cfg, root, arm, "balanced", smoke=True)
        launch = json.loads((root / "launch.json").read_text())
        complete = json.loads((root / "complete.json").read_text())
        terminal = json.loads((root / "terminal_calibration.json").read_text())
        if launch["probe_target"] != target or launch["source_step"] != 1 or complete["step"] != 2:
            raise ValueError("Incorrect source step, probe assignment or smoke budget")
        for stage in ("source_recalibrated", "final_recalibrated"):
            row = terminal[stage]
            print(direction, stage, target, "real joint", row["held_real_joint"],
                  "probe", row["held_probe"], "swap", row["held_swap_joint"], flush=True)
    print("R18 early bidirectional preflight passed", flush=True)


def main():
    if socket.gethostname().startswith("lo-") or not os.getenv("SLURM_JOB_ID"):
        raise SystemExit("Slurm compute allocation required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=SPEC)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--name")
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    early = yaml.safe_load(SPEC.read_text())
    late = yaml.safe_load(age_batch.SPEC.read_text())
    if (args.config != SPEC or tuple(early["order"]) != STEPS or RETRY not in late["order"]
            or early["setting"] != "IBI-R18-EARLY-S1" or late["setting"] != "IBI-R18-AGE-S1"
            or early["template_sha256"] != late["template_sha256"]
            or early["template_sha256"] != sha(BASE / "transfer_s0.yaml")
            or early["color_sha256"] != late["color_sha256"]
            or early["color_sha256"] != sha("../data/HexDigitsV2OODColors/manifest.json")):
        raise ValueError("Changed age specification, transfer settings, or data")
    groups = dict(matrix(early, late))
    if len(groups) != 35 or len({r[0] for runs in groups.values() for r in runs}) != 210:
        raise ValueError("Incomplete matrix")
    if args.smoke:
        with tempfile.TemporaryDirectory(dir="logs", prefix="smoke-r18-early-") as tmp:
            preflight(early, late, Path(tmp))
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
