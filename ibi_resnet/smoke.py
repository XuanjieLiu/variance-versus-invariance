"""Short CUDA preflight on real pages. All temporary weights live on the worker."""
import json
import os
from pathlib import Path
import socket
import tempfile

import torch
import yaml

from .train import cache, train_run, sha
from .model import ResNetAE


def check(cfg, root, train, val, device):
    train_run(cfg, root, train, val, device, smoke=True, stop_step=1)
    train_run(cfg, root, train, val, device, smoke=True, resume=True)
    index = json.loads((root / "checkpoint_index.json").read_text())
    assert index["completed"] and len(index["records"]) == 5
    for rec in index["records"]:
        path = root / rec["file"]
        assert rec["status"] == "HOLD" and sha(path) == rec["sha256"]
        cp = torch.load(path, map_location="cpu", weights_only=False)
        assert cp["step"] == rec["step"]
        ResNetAE().load_state_dict(cp["model"], strict=True)
        del cp
    return (json.loads((root / "launch.json").read_text())["initial_model_sha256"],
            sha(root / "orders.json"))


def main():
    if not os.environ.get("SLURM_JOB_ID") or socket.gethostname().startswith("lo-"):
        raise SystemExit("Use srun on a GPU worker")
    dev = torch.device("cuda")
    torch.set_num_threads(4)
    ctrl = None
    for arm in ("content", "factorized", "joint", "entangled"):
        cfg = yaml.safe_load(Path(f"configs/hex/resnet18/{arm}_s0.yaml").read_text())
        if ctrl is None:
            ctrl = {k: v for k, v in cfg.items() if k != "arm"}
            train, val = cache(cfg, dev, True)
        assert cfg["arm"] == arm and all(cfg[k] == v for k, v in ctrl.items())
        with tempfile.TemporaryDirectory(prefix="smoke-ibi-resnet-", dir=os.getenv("SLURM_TMPDIR")) as tmp:
            signatures = check(cfg, Path(tmp) / arm, train, val, dev)
            if arm == "content":
                first = signatures
            assert signatures == first
        print("preflight pass", arm, signatures, flush=True)
    print("All 4 preflights passed", torch.cuda.get_device_name(), flush=True)


if __name__ == "__main__":
    main()
