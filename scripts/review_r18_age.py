"""Audit IBI-R18-AGE-S1 and optional IBI-R18-EARLY-S1 logs locally or on a Slurm worker.

    python scripts/review_r18_age.py --root logs --output /tmp/age.json
    python scripts/review_r18_age.py --include-early --root logs --output /tmp/dense.json

The default reproduces the original 270-cell audit. The dense grid adds 180
transfers and replaces only the 30 failed/unstarted T125000 cells with retries.
Missing/unfinished runs are listed. Invalid completed runs fail the audit. Never pool
the two directions, count masks as seeds, or duplicate the random initialization.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import socket
from statistics import mean


STEPS = (0, 250, 1250, 2500, 12500, 50000, 125000, 250000)
EARLY_STEPS = (1, 10, 25, 50, 100)
MASKS = ("balanced", "checker", "reverse")
ARMS = {"R": "factorized", "F": "factorized", "E": "entangled"}
PROBE = {"COLOR": "character", "CHAR": "color"}
EVAL = [0, 1, 10, 25, 50, 100] + list(range(250, 10001, 250))
METRICS = (
    "held_probe", "held_probe_zc", "held_probe_zs", "old_probe", "visible_probe",
    "held_swap_joint", "held_swap_char", "held_swap_color", "held_swap_color_from_content_donor",
    "held_swap_char_from_style_donor", "held_self_joint", "old_self_joint", "old_self_color",
    "old_self_char", "held_mse", "val_visible_mse",
)


def grid(include_early):
    return (0, *EARLY_STEPS, *STEPS[1:]) if include_early else STEPS


def expected(include_early=False):
    for direction in PROBE:
        for step in grid(include_early):
            for seed in (1, 2, 3):
                for arm in ("FE" if step else "R"):
                    for mask in MASKS:
                        if direction == "COLOR" and step == 250000:
                            name = f"20261225__IBI-R18-FT-{ARMS[arm].upper()}-{mask.upper()}-STANDARD-S{seed}"
                        else:
                            prefix = "20261229__IBI-R18-AGE"
                            if step in EARLY_STEPS:
                                prefix = "20261231__IBI-R18-EARLY"
                            elif include_early and step == 125000 and (arm, seed) != ("F", 1):
                                prefix = "20261231__IBI-R18-RETRY"
                            name = f"{prefix}-{arm}-T{step}-S{seed}-{direction}-{mask.upper()}"
                        yield name, (direction, step, seed, arm, mask)


def check(valid, why):
    if not valid:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_bytes())


def view(before, after):
    return {k: [before[k], after[k], after[k] - before[k]] for k in METRICS}


def audit(path, direction, step, seed, arm, mask):
    def get(name):
        return load(path / (name + ".json"))

    cfg, launch, done = get("config"), get("launch"), get("complete")
    trace, bn, index = get("metrics"), get("bn_audit"), get("checkpoint_index")
    cal, old = get("terminal_calibration"), get("old_calibration")
    source = launch["source"]
    check(all(x["run"] == path.name for x in (launch, done, index, cal, old)), "run identity")
    if path.name.startswith("20261231__"):
        setting = "IBI-R18-EARLY-S1" if step in EARLY_STEPS else "IBI-R18-AGE-S1"
        check(cfg["setting"] == setting, "wrong transfer setting")
    if path.name.startswith(("20261229__", "20261231__")):
        check(launch["direction"] == cfg["direction"] == direction.lower()
              and launch["probe_target"] == PROBE[direction] and launch["source_step"] == step,
              "probe target or source step")
    check(not launch["smoke"] and launch["arm"] == ARMS[arm] and launch["split"] == mask
          and cfg["age"] == step and cfg["source_seed"] == launch["source_seed"] == seed
          and source == cfg["sources"][ARMS[arm]]
          and source["run"] == f"20261225__IBI-R18-HEX-{ARMS[arm].upper()}-S{seed}", "source identity")
    check(cfg["steps"] == launch["steps"] == done["step"] == 10000 and cfg["seed"] == 0
          and cfg["batch"] == 510 and launch["examples"] == 5100000
          and (cfg["lr"], cfg["weight_decay"]) == (1e-4, .01), "budget or optimizer")
    manifest = get("data_manifest")
    rows = 16 if direction == "COLOR" else 6
    support = launch["mask"]
    check(launch["n_visible"] == rows * 4 * 256 and manifest["images_per_visible_cell"] == 256
          and manifest["support"] == mask and support == manifest["mask"] and len(support) == rows
          and all(len(row) == 8 and sum(row) == 4 for row in support)
          and all(sum(col) == rows // 2 for col in zip(*support)), "unbalanced support")
    check([r["step"] for r in trace] == EVAL and done["n_eval"] == len(EVAL)
          and trace[0] == done["baseline"] and trace[-1] == done["final"]
          and done["best"] == min(trace[1:], key=lambda r: r["val_visible_mse"]), "evaluation history")
    updates = 0
    for line in (path / "train.jsonl").read_text().splitlines():
        rec = json.loads(line)
        updates += rec["count"]
        check(rec["step"] == updates and rec["count"] > 0 and math.isfinite(rec["mse"]), "training log")
    check(updates == 10000, "incomplete training log")
    records = {r["role"]: r for r in index["records"]}
    check(index["completed"] and records["resume"]["step"] == 10000
          and records["best_visible_val"]["step"] == index["best_step"] == done["best"]["step"],
          "checkpoint selection")
    check(launch["variant"] == bn["variant"] == "standard" and not (bn["freeze_stats"] or bn["freeze_affine"])
          and bn["expected_bn_updates"] == 10000 and bn["layers"] == len(bn["max_abs_delta"]) == 23
          and all(v["num_batches_tracked"] == 10000 and all(map(math.isfinite, v.values()))
                  for v in bn["max_abs_delta"].values()), "BN state")
    check(cal["checkpoint_sha256"] == old["checkpoint_sha256"] == records["resume"]["sha256"]
          and cal["draw_sha256"] == launch["draw_sha256"]
          and (cal["first_batch"], cal["last_batch"], cal["bn_layers"], cal["momentum"]) == (9745, 10000, 23, .1)
          and cal["source_recalibrated"]["step"] == 0 and cal["final_recalibrated"]["step"] == 10000
          and old["before"] == trace[-1] and old["batches"] == 100, "calibration")
    for r in trace + [done["bn_only"], cal["source_recalibrated"], cal["final_recalibrated"], old["after"]]:
        check(all(map(math.isfinite, r.values())) and all(0 <= r[k] <= 1 for k in METRICS if "mse" not in k)
              and min(r[f"{k}_real_joint"] for k in ("old", "held", "visible")) >= .99, "metrics or templates")
    signatures = {
        ("source", arm, seed, step): source["sha256"],
        ("draw", direction): launch["draw_sha256"],
        ("support", direction, mask): manifest["train_order_sha256"],
        ("old_draw",): old["draw_sha256"],
    }
    scores = dict(raw=view(trace[0], trace[-1]), matched=view(cal["source_recalibrated"], cal["final_recalibrated"]),
                  recovery=view(trace[-1], old["after"]))
    return dict(job=launch["job"], direction=direction, epoch=step / 2500, seed=seed, arm=arm,
                mask=mask, source_sha256=source["sha256"], draw_sha256=launch["draw_sha256"],
                scores=scores, best_step=index["best_step"]), signatures


def average(rows):
    return {mode: {key: [mean(v) for v in zip(*(r[mode][key] for r in rows))] for key in METRICS}
            for mode in rows[0]}


def aggregate(runs, steps=STEPS):
    result = []
    for direction in PROBE:
        for step in steps:
            arms = "FE" if step else "R"
            paired = {}
            for seed in (1, 2, 3):
                if not all((direction, step, seed, a, m) in runs for a in arms for m in MASKS):
                    continue
                paired[seed] = {a: average([runs[direction, step, seed, a, m]["scores"] for m in MASKS])
                                for a in arms}
            if not paired:
                continue
            row = dict(direction=direction, epoch=step / 2500, complete_seeds=list(paired), by_seed=paired)
            if len(paired) == 3:
                row["mean"] = {a: average([s[a] for s in paired.values()]) for a in arms}
            if step:
                def contrast(s):
                    return {m: {k: s["F"][m][k][2] - s["E"][m][k][2] for k in METRICS} for m in s["F"]}
                row["gain_difference"] = {seed: contrast(s) for seed, s in paired.items()}
                if "mean" in row:
                    row["gain_difference"]["mean"] = contrast(row["mean"])
            result.append(row)
    return result


def timing(runs, summaries, steps=STEPS):
    """Apply the registered directional screen on the complete age grid only.

    A numerical pass still needs manual checks for ceiling, fit and retention.
    Missing ages break adjacency and can hide an earlier qualifying pair.
    """
    results = []
    for direction in PROBE:
        full = {r["epoch"]: r for r in summaries
                if r["direction"] == direction and "mean" in r}
        for metric in ("held_swap_joint", "held_probe"):
            points, pairs = [], []
            for step in steps[1:]:
                age = step / 2500
                row = full.get(age)
                point = {"epoch": age, "passes": None}
                if row is not None:
                    gains = [row["mean"][a]["matched"][metric][2] for a in "FE"]
                    contrasts = [row["gain_difference"][s]["matched"][metric] for s in (1, 2, 3)]
                    balanced = mean(
                        runs[direction, step, s, "F", "balanced"]["scores"]["matched"][metric][2]
                        - runs[direction, step, s, "E", "balanced"]["scores"]["matched"][metric][2]
                        for s in (1, 2, 3))
                    point.update(gains_FE=gains, paired=contrasts, mean=mean(contrasts),
                                 balanced=balanced, passes=min(*contrasts, balanced, gains[0]) > 0)
                if points and points[-1]["passes"] and point["passes"]:
                    pairs.append([points[-1]["epoch"], age])
                points.append(point)
            results.append(dict(direction=direction, metric=metric, ages=points,
                                qualifying_pairs=pairs, left_censored=points[0]["passes"] is True
                                and points[1]["passes"] is True))
    return results


def review(root, include_early=False):
    steps = grid(include_early)
    plan = list(expected(include_early))
    n_expected = 450 if include_early else 270
    check(len(plan) == len({name for name, _ in plan}) == len({key for _, key in plan}) == n_expected,
          "incomplete or duplicate transfer plan")
    runs, missing, unfinished, errors = {}, [], {}, {}
    checks = defaultdict(lambda: defaultdict(list))
    for name, key in plan:
        path = root / name
        try:
            if not path.exists():
                missing.append(name)
            elif not (path / "complete.json").exists():
                trace = path / "metrics.json"
                unfinished[name] = load(trace)[-1]["step"] if trace.exists() else None
            else:
                record, signatures = audit(path, *key)
                runs[key] = dict(run=name, **record)
                for kind, digest in signatures.items():
                    checks[kind][digest].append(key)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            errors[name] = str(exc)
    for kind, groups in checks.items():
        if len(groups) > 1:
            for keys in groups.values():
                for key in keys:
                    if key in runs:
                        errors[runs.pop(key)["run"]] = f"Inconsistent {kind}"
    summaries = aggregate(runs, steps)
    return dict(expected=n_expected, valid=len(runs), missing=missing, unfinished=unfinished, invalid=errors,
                probe_target=PROBE, units="Fractions or MSE. [start, end, change]. F minus E gains. "
                "Recovery compares the native endpoint to the old-domain BN clone. Shared random R at epoch 0.",
                runs=list(runs.values()), summaries=summaries, timing=timing(runs, summaries, steps))


def main():
    if socket.gethostname().startswith("lo-"):
        raise SystemExit("Use a local copy of the logs or a Slurm compute node")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-early", action="store_true",
                        help="Add source steps 1/10/25/50/100 and substitute five T125000 retry bundles")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("Missing logs directory")
    report = review(args.root, args.include_early)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("Valid", report["valid"], "missing", len(report["missing"]),
          "unfinished", len(report["unfinished"]), "invalid", len(report["invalid"]))
    if report["invalid"]:
        raise SystemExit("Inspect invalid runs in the output")


if __name__ == "__main__":
    main()
