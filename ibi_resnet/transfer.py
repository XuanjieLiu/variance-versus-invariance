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
from .old_calibration import calibrated_copy, old_pool, recover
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
            or launch["arm"] != arm or launch["seed"] != cfg.get("source_seed", 0) or launch["smoke"]
            or done["step"] != 250000 or done["final"] != history[-1] or cfg["age"] not in ages
            or len(ages) != 38 or len(orders) != 100
            or [r["step"] for r in history] != sorted(set(ages + list(range(2500, 250001, 2500))))
            or any(not math.isfinite(v) for r in history for v in r.values())
            or min(r["real_joint"] for r in history) < .99
            or [r["step"] for r in index["records"] if r["role"] == "snapshot"] != ages):
        raise ValueError(f"Incomplete source {root}")
    path = root / "snapshots" / f"step_{cfg['age']:07d}.pt"
    record, = [r for r in index["records"] if r["role"] == "snapshot" and r["step"] == cfg["age"]]
    digest = sha(path)
    spec = cfg["sources"][arm]
    if (record["file"] != str(path.relative_to(root)) or record["bytes"] != path.stat().st_size
            or digest != record["sha256"] or spec.get("sha256") not in (None, digest)):
        raise ValueError(f"Unexpected source snapshot {path}")
    spec["sha256"] = digest
    if verify_all:
        for r in index["records"]:
            p = root / r["file"]
            if p.stat().st_size != r["bytes"] or sha(p) != r["sha256"]:
                raise ValueError(f"Corrupt checkpoint {p}")
        print(f"verified {arm}: {len(ages)} snapshots + recovery", flush=True)
    cp = torch.load(path, map_location="cpu", weights_only=True)
    snapshot_row, = [r for r in history if r["step"] == cfg["age"]]
    if (cp["run"] != root.name or cp["step"] != cfg["age"] or cp["config"]["arm"] != arm
            or cp["config"]["seed"] != launch["seed"] or cp["validation"] != snapshot_row):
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


class BatchNormControl:
    """Configure every encoder and decoder BN. Reapply modes after each validation."""

    def __init__(self, model, variant):
        if variant not in ("standard", "stats", "affine", "both"):
            raise ValueError(f"Unknown BN control: {variant}")
        self.variant = variant
        self.freeze_stats = variant in ("stats", "both")
        self.freeze_affine = variant in ("affine", "both")
        self.layers = {k: m for k, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)}
        if not self.layers or not all(m.affine and m.track_running_stats for m in self.layers.values()):
            raise ValueError("Expected affine BN with running statistics")
        self.initial = {k: copy.deepcopy(m.state_dict()) for k, m in self.layers.items()}
        for m in self.layers.values():
            m.requires_grad_(not self.freeze_affine)

    def train(self, model):
        model.train()
        if self.freeze_stats:
            for m in self.layers.values():
                m.eval()

    def audit(self, steps):
        expected = 0 if self.freeze_stats else steps
        checks = {}
        for name, m in self.layers.items():
            old = self.initial[name]
            delta = {k: (v - old[k]).abs().max().item() for k, v in m.state_dict().items()}
            if (m.num_batches_tracked.item() != old["num_batches_tracked"].item() + expected
                    or (self.freeze_stats and (delta["running_mean"] or delta["running_var"]))
                    or (self.freeze_affine and (delta["weight"] or delta["bias"]))
                    or not all(map(math.isfinite, delta.values()))):
                raise ValueError(f"BN control violated at {name}: {delta}")
            checks[name] = delta
        return dict(variant=self.variant, freeze_stats=self.freeze_stats,
                    freeze_affine=self.freeze_affine, expected_bn_updates=expected,
                    layers=len(checks), max_abs_delta=checks)


def run(cfg, root, arm, split, *, smoke=False, verify=False):
    cfg = copy.deepcopy(cfg)
    torch.manual_seed(cfg["seed"])
    model, pairing = source(cfg, arm, verify_all=verify)
    variant = cfg.get("variant", "standard")
    intervention = BatchNormControl(model, variant)
    paired = variant == "standard" and cfg.get("old_recalibrate", False)
    if paired:
        source_model = copy.deepcopy(model)
    root.mkdir(parents=True, exist_ok=False)
    steps, batch = (2 if smoke else cfg["steps"]), cfg["batch"]
    print(f"Loading {arm} {split} source and OOD splits", flush=True)
    direction = cfg.get("direction", "color")
    if direction == "char":
        from .age_data import load_newchar
        data, cells, target = load_newchar(split), 24, "color"
    elif direction == "color":
        data, cells, target = load_transfer(split), 64, "character"
    else:
        raise ValueError(f"Unknown shift {direction}")
    if (len(data["train"]), len(data["visible_val"])) != (256*cells, 64*cells):
        raise ValueError("Invalid visible support")
    atomic(root / "data_manifest.json", data.pop("manifest"))
    train, visible = images(data.pop("train")), images(data.pop("visible_val"))
    sets = [tuple(map(images, data[k])) for k in ("old_fit", "old_score", "new_fit", "new_score")]
    if [len(t[0]) for t in sets] != [4096, 4096, 128*cells, 512*cells]:
        raise ValueError("Unbalanced evaluation data")
    mask = data["mask"]
    del data
    order = torch.randint(len(train), (steps, batch), generator=torch.Generator().manual_seed(cfg["seed"]))
    digest = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    order = order.cuda()
    launch = dict(run=root.name, source=cfg["sources"][arm], arm=arm, split=split,
                  source_step=cfg["age"], direction=direction, probe_target=target,
                  variant=variant, source_seed=cfg.get("source_seed", 0),
                  job=os.environ["SLURM_JOB_ID"], host=socket.gethostname(), smoke=smoke,
                  git=os.getenv("IBI_GIT"), code=os.getenv("IBI_CODE"), torch=str(torch.__version__),
                  config_sha256=os.getenv("IBI_CONFIG_SHA"), draw_sha256=digest, steps=steps,
                  examples=steps*batch, n_visible=len(train), mask=mask.int().tolist())
    atomic(root / "launch.json", launch)
    atomic(root / "config.json", cfg)
    start_hash = state_hash(model)
    model.eval()
    ev = Evaluator(model, *sets, mask)
    if ev.probe_target != target:
        raise ValueError("Probe and OOD direction disagree")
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
    if min(baseline[g + "_real_joint"] for g in ("old", "held", "visible")) < .99:
        raise ValueError("Real-image template control failed")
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
    intervention.train(model)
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
                intervention.train(model)
            if checkpoint or count == 0:
                start = time.monotonic()
    if state_hash(model) == start_hash:
        raise ValueError("Model did not change")
    audit = intervention.audit(steps)
    atomic(root / "bn_audit.json", audit)
    print("BN verified", variant, audit["layers"], "layers", audit["expected_bn_updates"],
          "updates", flush=True)
    if smoke:
        check = torch.load(current, map_location="cpu", weights_only=True)
        if check["step"] != steps or not check["optimizer"]["state"]:
            raise ValueError("Recovery state invalid")
        model.load_state_dict(check["model"], strict=True)
        if abs(val_loss(model, visible) - history[-1]["val_visible_mse"]) > 1e-6:
            raise ValueError("Reload changed visible validation")
    if cfg.get("old_recalibrate", False):
        metadata = dict(run=root.name, arm=arm, split=split, variant=variant, step=steps,
                        source_seed=cfg.get("source_seed", 0), eval_job=launch["job"],
                        code=launch["git"], checkpoint_sha256=records["current"]["sha256"])

        def score(m):
            return evaluate(m, steps)

        old = recover(model, old_pool(root, smoke=smoke), history[-1], score, **metadata)
        atomic(root / "old_calibration.json", old)
        if paired:
            # Match audit_transfer_bn: same initial source buffers and OOD minibatch tail.
            from .audit_transfer_bn import copy_stats
            end = copy.deepcopy(model)
            copy_stats(source_model, end)
            tail = order[-256:]
            terminal = dict(**metadata, first_batch=steps-len(tail)+1, last_batch=steps,
                            draw_sha256=digest, momentum=.1, bn_layers=audit["layers"],
                            source_recalibrated=evaluate(calibrated_copy(source_model, train, tail), 0),
                            final_recalibrated=score(calibrated_copy(end, train, tail)))
            atomic(root / "terminal_calibration.json", terminal)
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
