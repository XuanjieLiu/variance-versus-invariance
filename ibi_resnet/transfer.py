"""IBI-T1: paired reconstruction-only transfer from frozen source snapshots."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import tempfile
import time

import torch
from torch.nn import functional as F
import yaml

from .model import ResNetAE
from .train import atomic, file_record, sha, state_hash
from .transfer_data import load_transfer
from .transfer_eval import Evaluator


def source(cfg, arm, verify_all=False):
    root = Path("logs") / cfg["sources"][arm]["run"]
    read = lambda f: json.loads((root / f).read_text())
    index, launch, done = map(read, ["checkpoint_index.json", "launch.json", "complete.json"])
    history, orders = read("validation.json"), read("orders.json")
    ages = launch["snapshots"]
    if (not index["completed"] or any(x["run"] != root.name for x in (index, launch, done))
            or launch["arm"] != arm or launch["seed"] != 0 or launch["smoke"]
            or done["step"] != cfg["age"] or done["final"] != history[-1]
            or len(ages) != 38 or len(orders) != 100
            or [r["step"] for r in history] != sorted(set(ages + list(range(2500, 250001, 2500))))
            or any(not math.isfinite(v) for r in history for v in r.values())
            or min(r["real_joint"] for r in history) < .99
            or [r["step"] for r in index["records"] if r["role"] == "snapshot"] != ages):
        raise ValueError(f"Incomplete source {root}")
    path = root / "snapshots" / f"step_{cfg['age']:07d}.pt"
    if sha(path) != cfg["sources"][arm]["sha256"]:
        raise ValueError(f"Unexpected source snapshot {path}")
    if verify_all:
        for r in index["records"]:
            p = root / r["file"]
            if p.stat().st_size != r["bytes"] or sha(p) != r["sha256"]:
                raise ValueError(f"Corrupt checkpoint {p}")
        print(f"verified {arm}: {len(ages)} snapshots + recovery", flush=True)
    cp = torch.load(path, map_location="cpu", weights_only=True)
    if (cp["run"] != root.name or cp["step"] != cfg["age"] or cp["config"]["arm"] != arm
            or cp["validation"] != history[-1]):
        raise ValueError(f"Wrong source metadata {path}")
    model = ResNetAE()
    model.load_state_dict(cp["model"], strict=True)
    del model.content_head, model.style_head, model.joint_head
    return model.to("cuda", memory_format=torch.channels_last), (orders, launch["initial_model_sha256"])


def recon(model, x):
    return model.decode(*model.encode(x))


@torch.no_grad()
def val_loss(model, visible):
    model.eval()
    scores = [F.mse_loss(recon(model, x), x, reduction="sum") for x in visible.split(512)]
    return (torch.stack(scores).double().sum() / visible.numel()).item()


def images(t):
    return t.to("cuda", memory_format=torch.channels_last) if t.ndim == 4 else t.cuda()


def run(cfg, root, arm, split, *, smoke=False, verify=False):
    torch.manual_seed(cfg["seed"])
    model, pairing = source(cfg, arm, verify_all=verify)
    root.mkdir(parents=True, exist_ok=False)
    steps, batch = (2 if smoke else cfg["steps"]), cfg["batch"]
    print(f"Loading {arm} {split} source and OOD splits", flush=True)
    data = load_transfer(split)
    if (len(data["train"]), len(data["visible_val"])) != (16384, 4096):
        raise ValueError("Invalid visible support")
    atomic(root / "data_manifest.json", data.pop("manifest"))
    train, visible = images(data.pop("train")), images(data.pop("visible_val"))
    sets = [tuple(map(images, data[k])) for k in ("old_fit", "old_score", "new_fit", "new_score")]
    if [len(t[0]) for t in sets] != [4096, 4096, 8192, 32768]:
        raise ValueError("Unbalanced evaluation data")
    mask = data["mask"]
    del data
    order = torch.randint(len(train), (steps, batch), generator=torch.Generator().manual_seed(cfg["seed"]))
    digest = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    order = order.cuda()
    launch = dict(run=root.name, source=cfg["sources"][arm], arm=arm, split=split,
                  job=os.environ["SLURM_JOB_ID"], host=socket.gethostname(), smoke=smoke,
                  git=os.getenv("IBI_GIT"), code=os.getenv("IBI_CODE"), torch=str(torch.__version__),
                  config_sha256=os.getenv("IBI_CONFIG_SHA"), draw_sha256=digest, steps=steps,
                  examples=steps*batch, n_visible=len(train), mask=mask.int().tolist())
    atomic(root / "launch.json", launch)
    atomic(root / "config.json", cfg)
    start_hash = state_hash(model)
    model.eval()
    ev = Evaluator(model, *sets, mask)
    atomic(root / "probes.pt", ev.probes, binary=True)
    history = []
    best = None
    records = {}

    def evaluate(m, step):
        val = val_loss(m, visible)
        row = dict(step=step, val_visible_mse=val, **ev.evaluate(m))
        if not all(map(math.isfinite, row.values())):
            raise FloatingPointError(f"Invalid diagnostics step {step}")
        return row

    # Keep the source BN state intact. Only the clone sees calibration batches.
    baseline = evaluate(model, 0)
    history.append(baseline)
    atomic(root / "metrics.json", history)
    print("baseline", json.dumps(baseline), flush=True)
    bn = copy.deepcopy(model).train()
    n_bn = min(steps, cfg["bn_batches"])
    with torch.no_grad():
        for ids in order[:n_bn]:
            recon(bn, train.index_select(0, ids))
    bn_only = evaluate(bn, 0)
    atomic(root / "bn_only.json", dict(batches=n_bn, **bn_only))
    del bn
    if state_hash(model) != start_hash:
        raise ValueError("Calibration or evaluation modified source state")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    model.train()
    start = time.monotonic()
    acc = torch.zeros((), device="cuda")
    count = 0
    with (root / "train.jsonl").open("x") as out:
        for step, ids in enumerate(order.unbind(), 1):
            x = train.index_select(0, ids)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(recon(model, x), x)
            loss.backward()
            opt.step()
            acc += loss.detach()
            count += 1
            checkpoint = step in cfg["early"] or step % cfg["interval"] == 0 or step == steps
            if checkpoint or count == 50:
                row = dict(step=step, count=count, mse=acc.item()/count, seconds=time.monotonic()-start)
                line = json.dumps(row, allow_nan=False)
                print("train", line, flush=True)
                print(line, file=out, flush=True)
                acc.zero_()
                count = 0
            if checkpoint:
                row = evaluate(model, step)
                history.append(row)
                atomic(root / "metrics.json", history)
                print("eval", json.dumps(row), flush=True)
                payload = dict(run=root.name, model=model.state_dict(), step=step, arm=arm,
                               split=split, config=cfg, validation=row["val_visible_mse"])
                if best is None or row["val_visible_mse"] < best["val_visible_mse"]:
                    best = row
                    path = root / "best_val.pt"
                    atomic(path, payload, binary=True)
                    records["best"] = file_record(root, path, step, "best_visible_val")
                current = root / "current.pt"
                atomic(current, dict(**payload, optimizer=opt.state_dict(), draw_sha256=digest),
                       binary=True)
                records["current"] = file_record(root, current, step, "resume")
                atomic(root / "checkpoint_index.json", dict(run=root.name, completed=step == steps,
                       best_step=best["step"], records=list(records.values()),
                       pending=["paired_transfer_review", "timing_and_replication"]))
                model.train()
            if checkpoint or count == 0:
                start = time.monotonic()
    if state_hash(model) == start_hash:
        raise ValueError("Model did not change")
    if smoke:
        check = torch.load(current, map_location="cpu", weights_only=True)
        if check["step"] != steps or not check["optimizer"]["state"]:
            raise ValueError("Recovery state invalid")
        model.load_state_dict(check["model"], strict=True)
        if abs(val_loss(model, visible) - history[-1]["val_visible_mse"]) > 1e-6:
            raise ValueError("Reload changed visible validation")
    atomic(root / "complete.json", dict(run=root.name, step=steps, baseline=baseline, bn_only=bn_only,
           final=history[-1], best=best, n_eval=len(history), checkpoint_status="HOLD"))
    print(f"Completed {arm} {split} steps={steps}", flush=True)
    return pairing


def main():
    if socket.gethostname().startswith("lo-") or not os.getenv("SLURM_JOB_ID"):
        raise SystemExit("Slurm compute allocation required")
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--name")
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    cfg = yaml.safe_load(Path(args.config).read_text())
    pairs = {f"20261225__IBI-R18-FT-{arm.upper()}-{split.upper()}-S0": (arm, split)
             for arm in cfg["sources"] for split in cfg["splits"]}
    if len(pairs) != 12:
        raise ValueError("Expected four sources and three masks")
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="smoke-ibi-ft-", dir="logs") as tmp:
            ref = None
            for i, arm in enumerate(cfg["sources"]):
                pair = run(cfg, Path(tmp) / arm, arm, cfg["splits"][i % 3], smoke=True, verify=True)
                if ref is not None and ref != pair:
                    raise ValueError("Unpaired source initialization or training stream")
                ref = pair
        print("All transfer preflights passed", flush=True)
    else:
        run(cfg, Path("logs") / args.name, *pairs[args.name])


if __name__ == "__main__":
    main()
