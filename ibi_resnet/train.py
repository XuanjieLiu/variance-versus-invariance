"""Matched HexDigits source trajectories for the IBI study. No target data."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time

import torch
import yaml

from .data import load_split
from .evaluate import evaluate
from .model import ResNetAE, objective


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, value, *, binary=False):
    temp = path.with_name("." + path.name + ".tmp")
    if binary:
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def state_hash(model):
    h = hashlib.sha256()
    for name, v in model.state_dict().items():
        h.update(name.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def file_record(root, path, step, role):
    return dict(file=str(path.relative_to(root)), step=step, role=role, status="HOLD",
                sha256=sha(path), bytes=path.stat().st_size)


def cache(cfg, device, smoke):
    base = Path(cfg["data_dir"])
    if sha(base / "manifest.json") != cfg["dataset_manifest_sha256"]:
        raise ValueError("HexDigitsV2 manifest mismatch")
    print("Reading HexDigitsV2 train and val", flush=True)
    train = load_split(base / "train", max_pages=64 if smoke else None,
                       workers=cfg["workers"], uint8=True)
    val = load_split(base / "val", max_pages=32 if smoke else None, workers=cfg["workers"])
    if not smoke and (len(train[0]), len(val[0])) != (1280000, 160000):
        raise ValueError("Unexpected split sizes")
    for x, c, s in (train, val):
        count = (8 * c + s).bincount(minlength=128)
        if not count.eq(len(x) // 128).all():
            raise ValueError("Incomplete or imbalanced cache")
    val = tuple(v.to(device) for v in val)
    if device.type == "cuda" and torch.cuda.mem_get_info()[0] > (15 << 30):
        train = tuple(v.to(device) for v in train)
    print(f"Train cache={train[0].device} N={len(train[0])} val={len(val[0])}", flush=True)
    return train, val


def train_run(cfg, root, train, val, device, *, smoke=False, resume=False, stop_step=None):
    """Reconstruct order from (seed, epoch), including after a mid-epoch restart."""
    arm, batch, seed = cfg["arm"], cfg["batch_size"], cfg["seed"]
    n = len(train[0])
    if n % batch:
        raise ValueError("Batch size must divide the training pool")
    per_epoch = n // batch
    total = per_epoch * (2 if smoke else cfg["epochs"])
    milestones = sorted({0, 1, per_epoch, total}) if smoke else cfg["snapshot_steps"]
    if sorted(set(milestones)) != milestones or milestones[0] != 0 or milestones[-1] != total:
        raise ValueError("Require ordered unique checkpoints from 0 through the final update")
    torch.manual_seed(seed)
    model = ResNetAE()
    init_hash = state_hash(model)
    model.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total, eta_min=cfg["final_learning_rate"])
    current, index = root / "current.pt", root / "checkpoint_index.json"
    state = dict(run=root.name, completed=False, best_step=None, records=[], pending=[
        "source_acceptance", "matched_when_ibi_transfer", "mechanism_and_replication_review"])
    history, order_hashes = [], {}
    step = 0
    if resume:
        if (root / "complete.json").exists():
            raise ValueError("Completed run is immutable")
        # Restore only a trusted, locally generated recovery checkpoint.
        cp = torch.load(current, map_location="cpu", weights_only=False)
        if cp["config"] != cfg or cp["smoke"] != smoke or cp["run"] != root.name:
            raise ValueError("Run/config mismatch on resume")
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        schedule.load_state_dict(cp["scheduler"])
        step, history, order_hashes = cp["step"], cp["history"], cp["order_hashes"]
        state["records"] = cp["snapshots"]
        for rec in state["records"]:
            if (root / rec["file"]).stat().st_size != rec["bytes"]:
                raise ValueError("Existing snapshot incomplete")
        torch.set_rng_state(cp["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(cp["cuda_rng"])
        del cp
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root / "snapshots").mkdir()
        (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        atomic(root / "launch.json", dict(run=root.name, arm=arm, seed=seed, device=str(device),
               initial_model_sha256=init_hash, steps_per_epoch=per_epoch, snapshots=milestones,
               total=total, train_items=n, val_items=len(val[0]), smoke=smoke,
               node=socket.gethostname(), job=os.getenv("SLURM_JOB_ID"), torch=str(torch.__version__),
               git=os.getenv("IBI_GIT"), config_sha256=os.getenv("IBI_CONFIG_SHA")))
    print(f"run={root.name} arm={arm} initial_sha256={init_hash} step={step}/{total}", flush=True)

    def record():
        metrics = evaluate(model, val, arm, batch_size=batch)
        row = dict(step=step, epoch=step / per_epoch, lr_next=optimizer.param_groups[0]["lr"],
                   **metrics)
        history.append(row)
        if step in milestones:
            path = root / "snapshots" / f"step_{step:07d}.pt"
            if path.exists():
                raise FileExistsError(f"Protecting existing snapshot {path}")
            atomic(path, dict(config=cfg, run=root.name, step=step,
                              model=model.state_dict(), validation=row), binary=True)
            state["records"].append(file_record(root, path, step, "snapshot"))
        print("val " + json.dumps(row, sort_keys=True), flush=True)
        save()

    def save():
        retained = [r for r in state["records"] if r["role"] == "snapshot"]
        best = min((r for r in history if r["step"] in milestones and r["step"] > 0),
                   key=lambda r: r["loss"], default=None)
        state["best_step"] = best["step"] if best else None
        atomic(current, dict(config=cfg, step=step, run=root.name, smoke=smoke,
               history=history, order_hashes=order_hashes, model=model.state_dict(),
               optimizer=optimizer.state_dict(), scheduler=schedule.state_dict(),
               snapshots=retained, cpu_rng=torch.get_rng_state(),
               cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None), binary=True)
        state["records"] = retained + [file_record(root, current, step, "resume")]
        atomic(root / "validation.json", history)
        atomic(root / "orders.json", order_hashes)
        atomic(index, state)

    if not resume:
        record()
    t0 = time.monotonic()
    model.train()
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    seen = 0
    for epoch in range(step // per_epoch, total // per_epoch):
        # Keep legacy ordering by default. Replicas use disjoint epoch seed ranges.
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.get("order_seed", seed) + epoch))
        digest = hashlib.sha256(perm.numpy().tobytes()).hexdigest()
        if order_hashes.setdefault(str(epoch), digest) != digest:
            raise ValueError("Sampling order changed on restart")
        print(f"epoch={epoch + 1} order_sha256={digest}", flush=True)
        order = perm.to(train[0].device).view(-1, batch)
        for ids in order[step % per_epoch:]:
            x, c, s = (v.index_select(0, ids).to(device) for v in train)
            x = x.float(memory_format=torch.channels_last).div_(127.5).sub_(1.)
            optimizer.zero_grad(set_to_none=True)
            vals = objective(model(x), x, c, s, arm)
            vals["loss"].backward()
            optimizer.step()
            schedule.step()
            step += 1
            sums += torch.stack([vals[k].detach() for k in ("loss", "recon", "supervised", "acc")])
            seen += 1
            checkpoint = step in milestones or step % per_epoch == 0
            if checkpoint or step % 100 == 0:
                stats = (sums / seen).tolist()
                if not all(map(math.isfinite, stats)):
                    raise FloatingPointError(f"Nonfinite at step {step}")
                entry = dict(step=step, count=seen, seconds=time.monotonic()-t0,
                             loss=stats[0], recon=stats[1], supervised=stats[2], acc=stats[3])
                with (root / "train.jsonl").open("a") as f:
                    f.write(json.dumps(entry) + "\n")
                print("train " + json.dumps(entry), flush=True)
                sums.zero_()
                seen = 0
                t0 = time.monotonic()
            if checkpoint:
                record()
            if stop_step == step:
                if not checkpoint:
                    save()
                return
    if [r["step"] for r in state["records"] if r["role"] == "snapshot"] != milestones:
        raise RuntimeError("Snapshot set incomplete")
    if resume and not any(r["role"] == "resume" for r in state["records"]):
        save()
    state["completed"] = True
    atomic(index, state)
    atomic(root / "complete.json", dict(run=root.name, step=step, final=history[-1],
           best_step=state["best_step"], count=len(milestones), checkpoint_status="HOLD"))
    print(f"Completed {arm}, {step} updates, {len(milestones)} protected snapshots", flush=True)


def main():
    if socket.gethostname().split(".")[0].startswith("lo-"):
        raise SystemExit("Use a Slurm compute node")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("Expected a run name")
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = torch.device("cuda")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(cfg["workers"])
    root = Path("logs") / args.name
    if root.exists() and not args.resume:
        raise FileExistsError(root)
    train, val = cache(cfg, device, False)
    train_run(cfg, root, train, val, device, resume=args.resume)


if __name__ == "__main__":
    main()
