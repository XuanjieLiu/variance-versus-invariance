"""Compare the matched audio IBI fine-tuning trajectories by source checkpoint."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

from plot_insnotes_ibi_continuation import ARMS, LABELS, read
from run_insnotes_upstream import write_json


OLDER = "20261129__VVI-IBI-INSNOTES-STFT-"
OLDER_R1 = "20261201__VVI-IBI-INSNOTES-STFT-"
NEWER = "20261206__VVI-IBI-INSNOTES-STFT-E9894-"
AGES = (7568, 9894)


def load_run(path, arm, steps, baseline):
    history = read(path / "validation_history.json")
    results = read(path / "test_results.json")
    protocol = read(path / "protocol.json")
    expected = {**baseline, "steps": steps, "arm": arm.lower()}
    if protocol != expected or [r["step"] for r in history] != list(range(500, steps + 1, 500)):
        raise ValueError(f"Unexpected protocol or incomplete history at {path}")
    best = min(history, key=lambda r: r["target"]["reconstruction_mse"])
    if results["final"]["step"] != steps or results["validation_best"]["step"] != best["step"]:
        raise ValueError(f"Checkpoint selection differs from the validation history at {path}")
    return history, results


def plot(output, name, title, histories, zeros, metric, percent):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    fig.subplots_adjust(left=.071, right=.982, top=.82, bottom=.103, wspace=.27, hspace=.44)
    fig.suptitle(title, x=.07, y=.974, ha="left", fontsize=19, fontweight="bold")
    for row, domain in enumerate(("target", "source")):
        for col, arm in enumerate(ARMS):
            ax = axes[row, col]
            for age, color in zip(AGES, ("#2D5495", "#B44C2C")):
                records = [{"step": 0, **zeros[age]}, *histories[age][arm]]
                vals = [metric(r[domain]) for r in records]
                if percent:
                    vals = [100 * val for val in vals]
                ax.plot([r["step"] for r in records], vals, color=color, linewidth=1.7,
                        marker="o", markersize=3, label=f"{age:,} source epochs")
            if histories[AGES[0]][arm][-1]["step"] > 10_000:
                ax.axvline(10_000, color="#596775", linestyle=":", linewidth=.9)
            ax.set_title(f"{LABELS[col]} · {'New' if domain == 'target' else 'Old'} instruments",
                         loc="left", fontsize=10.5, fontweight="semibold")
            ax.set_xlabel("Fine-tuning step")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k" if x else "0"))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE7EE")
            ax.spines[["right", "top"]].set_visible(False)
            if percent:
                ax.yaxis.set_major_formatter(PercentFormatter(100))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.064, .928), ncol=2, frameon=False)
    note = "Step 0 is zero-shot validation. In the 20k run, the dotted line marks the matched AdamW reset at 10k."
    fig.text(.070, .028, note, fontsize=9, color="#526273")
    fig.savefig(output / name, dpi=170)
    plt.close(fig)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run through Slurm")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("steps", type=int, choices=(10_000, 20_000))
    args = parser.parse_args()
    logs = args.output.parent
    old_base, new_base = (logs / f"{prefix}PREFLIGHT" for prefix in (OLDER, NEWER))
    old_probe, new_probe = (read(path / "preflight.json") for path in (old_base, new_base))
    for key in ("fixed_mapping", "lr", "matching_batch_digests"):
        if old_probe[key] != new_probe[key]:
            raise ValueError(f"Preflight did not match {key}")
    old_protocol, new_protocol = (read(path / "protocol.json") for path in (old_base, new_base))
    changed = {key for key in old_protocol.keys() | new_protocol.keys()
               if old_protocol.get(key) != new_protocol.get(key)}
    if changed != {"source_checkpoint", "source_checkpoint_sha256"}:
        raise ValueError(f"Unexpected protocol differences: {changed}")
    histories, zeros, results = {}, {}, {}
    for age, base, phase1, phase2, protocol in (
        (7568, old_base, OLDER, OLDER_R1, old_protocol),
        (9894, new_base, NEWER, NEWER, new_protocol),
    ):
        zeros[age] = read(base / "baseline_validation.json")
        histories[age] = {}
        results[age] = {"source_checkpoint": protocol["source_checkpoint"],
                        "source_checkpoint_sha256": protocol["source_checkpoint_sha256"],
                        "zero_shot": read(base / "baseline_test.json"), "arms": {}}
        for arm in ARMS:
            history, at_10k = load_run(logs / f"{phase1}{arm}", arm, 10_000, protocol)
            results[age]["arms"][arm] = {"10k": at_10k}
            if args.steps == 20_000:
                continued, at_20k = load_run(logs / f"{phase2}{arm}-R1", arm, 20_000, protocol)
                if continued[:len(history)] != history:
                    raise ValueError(f"Continuation did not preserve the {age}/{arm} history")
                results[age]["arms"][arm]["20k"] = at_20k
                history = continued
            histories[age][arm] = history
    args.output.mkdir()
    plot(args.output, "loss-curves.png", "Audio IBI · Reconstruction by source checkpoint",
         histories, zeros, lambda r: r["reconstruction_mse"], percent=False)
    plot(args.output, "pitch-curves.png", "Audio IBI · Fixed-map pitch by source checkpoint",
         histories, zeros, lambda r: r["accuracy"]["fixed_source"], percent=True)
    write_json(args.output / "comparison.json", {"steps": args.steps, "sources": results})
    print(f"IBI_SOURCE_COMPARISON_COMPLETE steps={args.steps} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
