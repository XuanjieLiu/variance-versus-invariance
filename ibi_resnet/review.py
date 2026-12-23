"""Verify a source run and record retention decisions. No deletion operations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
from tempfile import NamedTemporaryFile


def _verify(root, entry):
    name = entry["file"]
    path = root / name
    if (path.suffix != ".pt" or path.resolve() != path or not path.is_file()
            or path.relative_to(root).as_posix() != name):
        raise ValueError(f"Unsafe checkpoint path: {name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if path.stat().st_size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Checkpoint changed: {name}")


def review(run_dir, opinions):
    """Accept explicit per-file decisions only after all dependencies close."""
    root = Path(run_dir).resolve(strict=True)
    index = root / "checkpoint_index.json"
    raw = index.read_bytes()
    data = json.loads(raw)
    if data["run"] != root.name or opinions["run"] != data["run"]:
        raise ValueError("Run mismatch")
    rows = data["records"]
    files = {r["file"] for r in rows}
    decisions = opinions.get("decisions", {})
    if not rows or len(files) != len(rows) or not isinstance(decisions, dict) or decisions.keys() - files:
        raise ValueError("Missing, duplicate or unknown checkpoint entries")
    pending = opinions["pending"]
    if not isinstance(pending, list) or not all(isinstance(x, str) and x.strip() for x in pending):
        raise ValueError("pending must list outstanding experiments or reviews")
    closed = opinions.get("closed_dependencies", [])
    if not isinstance(closed, list) or not all(isinstance(x, str) for x in closed):
        raise ValueError("closed_dependencies must list reviewed dependencies")
    holds = list(pending)
    holds.extend(sorted(set(data.get("pending", [])) - set(closed)))
    final = max(r["step"] for r in rows)
    best = data["best_step"]
    receipt = root / "complete.json"
    if data["completed"] is not True or not receipt.is_file():
        holds.append("Source training incomplete")
    else:
        done = json.loads(receipt.read_bytes())
        if (done["run"] != data["run"] or done["step"] != final or done["best_step"] != best
                or done["count"] != sum(r["role"] == "snapshot" for r in rows)):
            raise ValueError("Completion receipt mismatch")
    if opinions.get("source_accepted") is not True:
        holds.append("Source review open")
    if opinions.get("downstream_closed") is not True:
        holds.append("Downstream review open")
    if best is None or not any(r["step"] == best and r["role"] == "snapshot" for r in rows):
        holds.append("Best snapshot unconfirmed")

    records = []
    for entry in rows:
        _verify(root, entry)
        name = entry["file"]
        reason, status, blockers = None, "HOLD", holds.copy()
        if name not in decisions:
            blockers.append("Unreviewed")
        else:
            opinion = decisions[name]
            choice, reason = opinion["decision"], opinion["reason"]
            if opinion["sha256"] != entry["sha256"]:
                raise ValueError(f"Stale opinion: {name}")
            if choice not in ("keep", "candidate") or not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"Missing decision or reason: {name}")
            if choice == "candidate" and (entry["step"] in (best, final) or entry["role"] != "snapshot"):
                blockers.append("Protected best, final or resume checkpoint")
            if not blockers:
                status = choice.upper()
        records.append({**entry, "status": status, "reason": reason, "blockers": blockers})
    if index.read_bytes() != raw:
        raise ValueError("Checkpoint index changed during review")
    return {"run": data["run"], "index_sha256": hashlib.sha256(raw).hexdigest(),
            "best_step": best, "final_step": final, "opinions": opinions, "records": records,
            "candidate_bytes": sum(r["bytes"] for r in records if r["status"] == "CANDIDATE")}


def main():
    if socket.gethostname().startswith("lo-"):
        raise SystemExit("Use a Slurm compute node")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--opinions", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.run, json.loads(args.opinions.read_bytes()))
    output = args.run / "checkpoint_review.json"
    with NamedTemporaryFile("w", encoding="utf8", dir=args.run, delete=False) as tmp:
        json.dump(result, tmp, indent=2, ensure_ascii=False)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, output)
    print(output, "candidate bytes", result["candidate_bytes"])


if __name__ == "__main__":
    main()
