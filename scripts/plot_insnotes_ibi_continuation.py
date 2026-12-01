"""Plot matched 0–20k audio IBI runs and compare their held-out endpoints."""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

from run_insnotes_upstream import write_json


LABELS = ("Keep V3", "Recon only", "Mixed recon")
ARMS = ("V3", "RECON", "MIXED")
COLORS = ("#2D5495", "#C15429", "#0D7968")
MARKERS = ("o", "s", "D")


def read(path):
    return json.loads(path.read_text())


def value(record, path):
    for key in path.split("."):
        record = record[key]
    return record


def plot(output, title, name, panels, zero, rows, note):
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.6))
    fig.subplots_adjust(left=.085, right=.98, top=.81, bottom=.12, wspace=.31, hspace=.40)
    fig.suptitle(title, x=.085, y=.975, ha="left", fontweight="bold", fontsize=21)
    for ax, (heading, metric, use_zero, percent, zoom) in zip(axes.flat, panels):
        for label, color, marker, record in zip(LABELS, COLORS, MARKERS, rows):
            points = [(r["step"], value(r, metric)) for r in record if r["step"] >= zoom]
            if use_zero:
                points.insert(0, (0, value(zero, metric)))
            x, y = zip(*points)
            ax.plot(x, [v * 100 for v in y] if percent else y, label=label, color=color,
                    linewidth=1.6, marker=marker, markersize=3,
                    linestyle="--" if marker == "D" else "-")
        if zoom < 10_000:
            ax.axvline(10_000, color="#555555", linewidth=.9, linestyle=":")
        ax.set_title(heading, loc="left", fontsize=11, fontweight="semibold")
        ax.set_xlabel("Fine-tuning step")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
        ax.grid(axis="y", color="#DFE7EE")
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(100))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.078, .92), ncol=3, frameon=False)
    fig.text(.085, .022, note, fontsize=9.0, color="#526273")
    fig.savefig(output / name, dpi=170)
    plt.close(fig)


def summarize_run(old_dir, new_dir, history):
    parent = read(old_dir / "test_results.json")["final"]
    results = read(new_dir / "test_results.json")
    best = min(history, key=lambda r: r["target"]["reconstruction_mse"])
    if parent["step"] != 10_000 or results["final"]["step"] != 20_000 or results["validation_best"]["step"] != best["step"]:
        raise ValueError(f"Inconsistent checkpoint steps at {new_dir}")
    return {
        "best_step": best["step"], "parent_test": parent, "test": results,
        "validation_last_2500": {
            str(r["step"]): {"train_loss": r["train_loss"],
                            "target_mse": r["target"]["reconstruction_mse"],
                            "source_mse": r["source"]["reconstruction_mse"],
                            "target_fixed_pitch": r["target"]["accuracy"]["fixed_source"]}
            for r in history if r["step"] >= 17_500
        },
    }


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run through Slurm")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    logs = args.output.parent
    original = "20261129__VVI-IBI-INSNOTES-STFT-"
    continued = "20261201__VVI-IBI-INSNOTES-STFT-"
    zero_dir = logs / f"{original}PREFLIGHT"
    zero = read(zero_dir / "baseline_validation.json")
    rows, summary = [], {}
    for arm in ARMS:
        old_dir, new_dir = logs / f"{original}{arm}", logs / f"{continued}{arm}-R1"
        history = read(new_dir / "validation_history.json")
        if ([r["step"] for r in history] != list(range(500, 20_001, 500))
                or history[:20] != read(old_dir / "validation_history.json")):
            raise ValueError(f"Incomplete or changed history at {new_dir}")
        summary[arm] = summarize_run(old_dir, new_dir, history)
        rows.append(history)
    args.output.mkdir()
    plot(args.output, "Audio IBI · Loss through 20,000 steps", "loss-curves.png", [
        ("Training loss (500-step mean)", "train_loss", False, False, 0),
        ("New instruments · reconstruction MSE", "target.reconstruction_mse", False, False, 0),
        ("Old instruments · reconstruction MSE", "source.reconstruction_mse", True, False, 0),
        ("Training loss · steps 10k–20k", "train_loss", False, False, 10_000),
        ("New instruments · last 2,500 steps", "target.reconstruction_mse", False, False, 17_500),
        ("Old instruments · steps 10k–20k", "source.reconstruction_mse", False, False, 10_000),
    ], zero, rows, "Dotted vertical line: AdamW state reset at step 10k. New-instrument zero-shot validation MSE: 3.01134 (outside the reconstruction panel).")
    plot(args.output, "Audio IBI · Validation metrics through 20,000 steps", "validation-metrics.png", [
        ("New instruments · fixed pitch", "target.accuracy.fixed_source", True, True, 0),
        ("Old instruments · fixed pitch", "source.accuracy.fixed_source", True, True, 0),
        ("Whistle · fixed pitch", "target.accuracy_by_style.15.fixed_source", True, True, 0),
        ("New instruments · macro code accuracy", "target.macro_codebook_accuracy", True, True, 0),
        ("New instruments · weighted purity", "target.weighted_purity", True, True, 0),
        ("New instruments · code perplexity", "target.usage_perplexity", True, False, 0),
    ], zero, rows, "Each point uses held-out validation recordings. Fixed pitch uses the original pre-fine-tuning code-to-pitch mapping.")
    write_json(args.output / "comparison.json", {"zero_shot": read(zero_dir / "baseline_test.json"), "arms": summary})
    print(f"IBI_CONTINUATION_REPORT_COMPLETE {args.output}", flush=True)


if __name__ == "__main__":
    main()
