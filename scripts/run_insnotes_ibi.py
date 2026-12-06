"""Matched new-instrument V3 constraint-removal pilot and read-only probe."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler
import yaml

from run_insnotes_upstream import sha256_file, write_json


ARMS = ("v3", "recon", "mixed")
SEED = 0
STEPS = 10_000
PITCHES = 12
FRAMES = 32
BATCH_SIZE = 32
MATCH_CHECK_STEPS = 10


class ReplaySampler(RandomSampler):
    """Advance the original sampler and workers without rereading old STFT arrays."""

    def __init__(self, dataset, generator, replay_steps):
        super().__init__(dataset, generator=generator)
        self.skip_until = replay_steps * BATCH_SIZE
        self.seen = 0

    def __iter__(self):
        for index in super().__iter__():
            self.seen += 1
            yield index, MATCH_CHECK_STEPS * BATCH_SIZE < self.seen <= self.skip_until


class Takes(Dataset):
    def __init__(self, root, split, styles, *, limit=None, train=False):
        self.by_style = {
            style: sorted((root / split).glob(f"ins{style:02}_*.npy"))[:limit]
            for style in styles
        }
        counts = {style: len(paths) for style, paths in self.by_style.items()}
        if not counts or len(set(counts.values())) != 1 or not min(counts.values()):
            raise ValueError(f"Expected a balanced nonempty split at {root / split}: {counts}")
        if limit is not None and min(counts.values()) != limit:
            raise ValueError(f"Insufficient takes at {root / split}: {counts}")
        self.takes = [(path, style) for style, paths in self.by_style.items() for path in paths]
        self.train = train

    def __len__(self):
        return len(self.takes) * (1 if self.train else 10)

    @staticmethod
    def notes(path, start):
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.ndim != 2 or data.shape[0] != 513 or data.shape[1] < 3959:
            raise ValueError(f"Unexpected STFT shape {data.shape} in {path}")
        idx = (start + np.arange(PITCHES)) % 120
        notes = np.stack([data[:-1, note * 33:note * 33 + FRAMES] for note in idx])
        return torch.from_numpy(notes.astype(np.float32, copy=False)), torch.from_numpy(idx % PITCHES)

    def __getitem__(self, item):
        if self.train:
            file_idx, skip_input = item if isinstance(item, tuple) else (item, False)
            start = random.randrange(120)
            if skip_input:
                return 0
        else:
            file_idx, group = divmod(item, 10)
            start = group * PITCHES
        path, style = self.takes[file_idx]
        notes, pitch = self.notes(path, start)
        return notes, pitch, torch.full((PITCHES,), style)

    def loader(self, replay_steps=0):
        generator = torch.Generator().manual_seed(SEED)
        sampler = ReplaySampler(self, generator, replay_steps) if replay_steps else None
        return DataLoader(
            self, batch_size=BATCH_SIZE, shuffle=self.train and sampler is None, sampler=sampler,
            num_workers=4, pin_memory=True, persistent_workers=self.train,
            generator=generator,
        )

    def manifest(self):
        return {str(style): [path.name for path in paths] for style, paths in self.by_style.items()}


def readouts(fit_x, score_x, fit_labels, score_labels):
    return {
        name: float(make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))
                    .fit(fit_x, fit_labels[:, axis]).score(score_x, score_labels[:, axis]))
        for axis, name in enumerate(("pitch", "instrument"))
    }


def confusion(codes, pitches):
    return np.bincount(codes * PITCHES + pitches, minlength=PITCHES ** 2).reshape(PITCHES, PITCHES)


def code_mapping(codes, pitches):
    q, pitch = linear_sum_assignment(-confusion(codes, pitches))
    return dict(zip(q.tolist(), pitch.tolist()))


def summary(scored, fixed, source_current, local_current):
    q, labels = scored["codes"], scored["labels"]
    counts = confusion(q, labels[:, 0])
    active = counts.sum(1) > 0
    used = counts[active].sum(1)
    p = used / len(q)
    maps = {"fixed_source": fixed, "current_source_train": source_current,
            "current_domain_train": local_current}
    decoded = {name: np.array([mapping[code] for code in q]) for name, mapping in maps.items()}
    matches = {name: value == labels[:, 0] for name, value in decoded.items()}
    by_style = {
        int(style): {name: float(correct[labels[:, 1] == style].mean())
                     for name, correct in matches.items()}
        for style in np.unique(labels[:, 1])
    }
    return {
        "notes": len(q), "reconstruction_mse": scored["mse"],
        "maps": maps, "accuracy": {name: float(value.mean()) for name, value in matches.items()},
        "assignment_agreement_fixed_current_source": sum(
            fixed[i] == source_current[i] for i in fixed) / PITCHES,
        "active_codes": int(active.sum()), "usage_perplexity": float(np.exp(-sum(p * np.log(p)))),
        "weighted_purity": float(counts.max(1).sum() / len(q)),
        "macro_codebook_accuracy": float((counts[active].max(1) / used).mean()),
        "counts_code_by_pitch": counts.tolist(), "accuracy_by_style": by_style,
    }


def flatten(value):
    return value.flatten(0, 1).detach().cpu().numpy()


def spectral_features(x):
    return x.mean(-1).reshape(-1, x.shape[-2]).cpu().numpy()


@torch.no_grad()
def measure(model, data, *, detailed=False, reconstruct=True):
    model.eval()
    fields = {"codes": [], "labels": []}
    if detailed:
        fields.update(content=[], style=[], spectrum=[])
    sse, elements = 0., 0
    for x, pitch, style in data.loader():
        x = x.cuda(non_blocking=True)
        ec, es = model.encode(x)
        eq, q, _ = model.quantize(ec, freeze_codebook=True)
        if reconstruct:
            diff = model.decode(eq, es) - x
            sse += float(diff.square().sum(dtype=torch.float64))
            elements += diff.numel()
        fields["codes"].append(q.reshape(-1).cpu().numpy())
        fields["labels"].append(torch.stack((pitch, style), dim=-1).reshape(-1, 2).numpy())
        if detailed:
            fields["content"].append(flatten(ec))
            fields["style"].append(flatten(es))
            fields["spectrum"].append(spectral_features(x))
    result = {name: np.concatenate(rows) for name, rows in fields.items()}
    result["mse"] = sse / elements if elements else None
    return result


@torch.no_grad()
def swap_audit(model, tested, fit, output):
    pitch = torch.arange(PITCHES)
    alternate = (pitch + 4) % PITCHES
    styles = list(tested.by_style)
    examples, spectra, labels, real_spectra = {}, [], [], []
    mse = []
    for i, style in enumerate(styles):
        other = styles[(i + 1) % len(styles)]
        for path_b, path_a in zip(tested.by_style[style], tested.by_style[other]):
            reference, _ = tested.notes(path_b, 0)
            donor, _ = tested.notes(path_a, 0)
            ref, src = reference.unsqueeze(0).cuda(), donor.unsqueeze(0).cuda()
            ca, _ = model.encode(src)
            _, sb = model.encode(ref)
            qa, _, _ = model.quantize(ca, freeze_codebook=True)
            swap = model.decode(qa, sb[:, alternate]).squeeze(0)
            spectra.append(spectral_features(swap))
            real_spectra.append(spectral_features(ref))
            labels.append(np.stack([pitch.numpy(), np.full(PITCHES, style)], axis=1))
            mse.append(float((swap - ref[0]).square().mean()))
            if i == 0 and not examples:
                examples = {"content_donor": donor.numpy(), "style_donor": reference[alternate].numpy(),
                            "expected": reference.numpy(), "swap": swap.cpu().numpy()}
    np.savez_compressed(output, **examples)
    real, swaps, desired = map(np.concatenate, (real_spectra, spectra, labels))
    return {
        "swap_notes": len(desired), "paired_reference_mse": float(np.mean(mse)),
        "real_reference_readout": readouts(fit["spectrum"], real, fit["labels"], desired),
        "swap_readout": readouts(fit["spectrum"], swaps, fit["labels"], desired),
    }


def evaluate(model, domains, split, fixed=None, detailed_dir=None):
    detailed = detailed_dir is not None
    fits = {name: measure(model, sets["calibration"], detailed=detailed, reconstruct=False)
            for name, sets in domains.items()}
    maps = {name: code_mapping(fit["codes"], fit["labels"][:, 0]) for name, fit in fits.items()}
    if fixed is None:
        fixed = maps["source"]
    result = {}
    for name, sets in domains.items():
        fit = fits[name]
        scored = measure(model, sets[split], detailed=detailed)
        result[name] = summary(scored, fixed, maps["source"], maps[name])
        if detailed:
            probes = {branch: readouts(fit[branch], scored[branch], fit["labels"], scored["labels"])
                      for branch in ("content", "style")}
            probes["code_instrument"] = readouts(
                np.eye(PITCHES)[fit["codes"]], np.eye(PITCHES)[scored["codes"]],
                fit["labels"], scored["labels"])["instrument"]
            result[name]["latent_readouts"] = probes
            result[name]["swap"] = swap_audit(
                model, sets[split], fit, detailed_dir / f"{name}_spectrogram_swaps.npz")
    return result


def model_from_checkpoint(config, checkpoint):
    from model.factory import get_model

    model = get_model(config["dataloader"], config["model_config"]).cuda()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"], strict=True)
    if not bool(model.vq._codebook.initted.item()):
        raise RuntimeError("Source codebook is not initialized")
    return model


def fit(model, v3_loss, train_data, arm, lr, steps, callback=None, *, start_step=0,
        expected_digests=None):
    torch.manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    loader = train_data.loader(replay_steps=start_step)
    generator = torch.Generator().manual_seed(SEED)
    codebook = {name: tensor.detach().clone() for name, tensor in model.vq.state_dict().items()}
    stream = iter(loader)
    model.train()
    losses = []
    example_digests = []
    for step in range(1, steps + 1):
        batch = next(stream, None)
        if batch is None:
            stream = iter(loader)
            batch = next(stream)
        if step <= MATCH_CHECK_STEPS:
            x, _, _ = batch
            example_digests.append(hashlib.sha256(x.numpy().tobytes()).hexdigest())
            if expected_digests is not None and example_digests[-1] != expected_digests[step - 1]:
                raise RuntimeError(f"Training sampler diverges from original preflight at step {step}")
        if arm == "mixed":
            perm = torch.randperm(BATCH_SIZE * PITCHES, generator=generator)
        if step <= start_step:
            continue
        x, _, _ = batch
        if arm == "mixed":
            x = x.flatten(0, 1)[perm].reshape_as(x)
        x = x.cuda(non_blocking=True)
        y, ec, eq, _, commit, es = model(x, freeze_codebook=True)
        loss = (v3_loss.compute_loss(y, ec, eq, commit, es, x)["total_loss"] if arm == "v3"
                else (y - x).square().mean() + .1 * commit)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == start_step + 1:
            for branch in (model.encoder, model.decoder):
                if not any(p.grad is not None and torch.any(p.grad != 0) for p in branch.parameters()):
                    raise RuntimeError("Missing encoder or decoder gradient")
        optimizer.step()
        if start_step and step == start_step + 1:
            print(f"IBI_RESUME_UPDATE step={step} loss={float(loss.detach()):.6f}", flush=True)
        losses.append(float(loss.detach()))
        if callback and (step % 500 == 0 or step == steps):
            callback(step, float(np.mean(losses)))
            model.train()
            losses.clear()
    if any(not torch.equal(value, model.vq.state_dict()[key]) for key, value in codebook.items()):
        raise RuntimeError("Frozen VQ state changed during fine-tuning")
    return example_digests, optimizer.state_dict()


def preflight(config, checkpoint, train_data, domains, output, matched_probe=None):
    from model.v3_loss import V3Loss

    fixed = (None if matched_probe is None else
             {int(key): value for key, value in matched_probe["fixed_mapping"].items()})
    baseline = evaluate(model_from_checkpoint(config, checkpoint), domains, "val", fixed=fixed)
    source = baseline["source"]
    fixed = source["maps"]["fixed_source"]
    if (source["accuracy"]["fixed_source"] < .95 or source["weighted_purity"] < .95
            or source["active_codes"] != PITCHES or source["usage_perplexity"] < 10):
        raise RuntimeError(f"Balanced source validation gate failed: {source}")
    write_json(output / "baseline_validation.json", baseline)
    loss_fn = V3Loss(config["loss_config"])
    trials = []
    if matched_probe is not None:
        lr = matched_probe["lr"]
    else:
        for lr in (3e-5, 1e-4):
            model = model_from_checkpoint(config, checkpoint)
            fit(model, loss_fn, train_data, "recon", lr, 60)
            scored = measure(model, domains["target"]["val"])
            trials.append({"lr": lr, "target_validation_mse": scored["mse"]})
            del model
        lr = min(trials, key=lambda row: row["target_validation_mse"])["lr"]
    digests = [fit(model_from_checkpoint(config, checkpoint), loss_fn, train_data, arm, lr, 10)[0]
               for arm in ARMS]
    expected = matched_probe["matching_batch_digests"] if matched_probe is not None else digests[0]
    if not all(value == expected for value in digests):
        raise RuntimeError("Preflight training note batches do not match")
    baseline = evaluate(model_from_checkpoint(config, checkpoint), domains, "test",
                        fixed=fixed, detailed_dir=output)
    write_json(output / "baseline_test.json", baseline)
    write_json(output / "preflight.json", {"lr": lr, "trials": trials, "fixed_mapping": fixed,
                                         "matching_batch_digests": digests[0]})
    print(f"IBI_PREFLIGHT_PASS lr={lr} source_validation={source['accuracy']['fixed_source']}", flush=True)


def run(arm, config, checkpoint, train_data, domains, output, probe, parent=None, check_resume=False):
    from model.v3_loss import V3Loss

    fixed = {int(key): value for key, value in probe["fixed_mapping"].items()}
    start_step = STEPS if parent else 0
    end_step = start_step + STEPS
    best = None
    history = []
    best_checkpoint = output / "validation_best.pt"
    if parent:
        history = json.loads((parent / "validation_history.json").read_text())
        if [row["step"] for row in history] != list(range(500, start_step + 1, 500)):
            raise ValueError("Expected the complete 0–10k phase before continuing")
        parent_best = min(history, key=lambda row: row["target"]["reconstruction_mse"])
        best = (parent_best["step"], parent_best["target"]["reconstruction_mse"])
        checkpoint = parent / "final.pt"
        best_checkpoint = parent / "validation_best.pt"
        parent_state = torch.load(checkpoint, map_location="cpu")
        if parent_state["step"] != start_step:
            raise ValueError("Parent checkpoint step does not match its history")
        parent_optimizer_available = "optimizer" in parent_state
        del parent_state
        write_json(output / "resume_lineage.json", {
            "parent_final": str(checkpoint), "parent_final_sha256": sha256_file(checkpoint),
            "parent_best_step": best[0], "parent_best_target_mse": best[1],
            "start_step": start_step, "end_step": end_step, "lr": probe["lr"],
            "optimizer_state": "fresh AdamW at 10k, matching the original continuation protocol",
            "parent_optimizer_available": parent_optimizer_available,
            "sampling": "advance original seed-0 sampler, crop RNG and mixed permutation RNG",
        })
    model = model_from_checkpoint(config, checkpoint)
    if check_resume:
        fit(model, V3Loss(config["loss_config"]), train_data, arm, probe["lr"], start_step + 1,
            start_step=start_step, expected_digests=probe["matching_batch_digests"])
        print("IBI_RESUME_PREFLIGHT_PASS", flush=True)
        return

    def assess(step, train_loss):
        nonlocal best, best_checkpoint
        result = evaluate(model, domains, "val", fixed=fixed)
        result.update(step=step, train_loss=train_loss)
        history.append(result)
        target_mse = result["target"]["reconstruction_mse"]
        if best is None or target_mse < best[1]:
            best = (step, target_mse)
            path = output / "validation_best.pt"
            torch.save({"model": model.state_dict(), "step": step}, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            best_checkpoint = path
        write_json(output / "validation_history.json", history)
        print(f"IBI_VALIDATION step={step} target_mse={target_mse:.6f} "
              f"fixed_target={result['target']['accuracy']['fixed_source']:.6f}", flush=True)

    _, optimizer = fit(model, V3Loss(config["loss_config"]), train_data, arm, probe["lr"],
                       end_step, assess, start_step=start_step,
                       expected_digests=probe["matching_batch_digests"])
    final_checkpoint = output / "final.pt"
    final_temp = final_checkpoint.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "step": end_step, "optimizer": optimizer}, final_temp)
    final_temp.replace(final_checkpoint)
    results = {}
    for role, step, path in (("final", end_step, final_checkpoint), ("validation_best", best[0], best_checkpoint)):
        saved = torch.load(path, map_location="cpu")
        if saved["step"] != step:
            raise RuntimeError(f"Checkpoint {path} disagrees with selected validation step {step}")
        model.load_state_dict(saved["model"], strict=True)
        del saved
        folder = output / role
        folder.mkdir()
        results[role] = {"step": step, **evaluate(model, domains, "test", fixed=fixed, detailed_dir=folder)}
    write_json(output / "test_results.json", results)
    print(f"IBI_COMPLETE arm={arm} best_step={best[0]} final_step={end_step}", flush=True)


def main():
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise SystemExit("Run the IBI pilot on a Slurm GPU compute node")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("preflight", *ARMS))
    for arg in ("checkpoint", "source", "target", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--check-resume", action="store_true")
    parser.add_argument("--preflight-dir", type=Path)
    parser.add_argument("--match-preflight", type=Path)
    args = parser.parse_args()
    if (args.check_resume and args.resume_from is None) or (args.arm == "preflight" and args.resume_from):
        parser.error("Resume checks require a parent fine-tuning run")
    if args.match_preflight and args.arm != "preflight":
        parser.error("--match-preflight is only for preflight")
    args.output.mkdir()
    sys.path.insert(0, str(Path.cwd()))
    config = yaml.safe_load(Path("cfg_v3_insnotes.yaml").read_text())
    source_styles = range(12)
    target_styles = range(12, 16)
    train_data = Takes(args.target, "train", target_styles, train=True)
    if len(train_data) != 320:
        raise ValueError("OOD training must contain exactly 80 takes per instrument")
    domains = {
        "source": {"calibration": Takes(args.source, "train", source_styles, limit=4),
                   "val": Takes(args.source, "val", source_styles, limit=4),
                   "test": Takes(args.source, "test", source_styles, limit=6)},
        "target": {"calibration": Takes(args.target, "train", target_styles, limit=4),
                   "val": Takes(args.target, "val", target_styles, limit=10),
                   "test": Takes(args.target, "test", target_styles, limit=10)},
    }
    protocol = {
        "seed": SEED, "steps": STEPS, "arm": args.arm, "source_checkpoint": str(args.checkpoint),
        "source_checkpoint_sha256": sha256_file(args.checkpoint),
        "dataset_manifests": {name: sha256_file(root / "manifest.json") for name, root in
                              (("source", args.source), ("target", args.target))},
        "train_takes": train_data.manifest(),
        "eval_takes": {name: {split: sets[split].manifest() for split in sets}
                       for name, sets in domains.items()},
    }
    preflight_dir = (args.preflight_dir or
                     args.checkpoint.parent.parent / "20261129__VVI-IBI-INSNOTES-STFT-PREFLIGHT")
    matched_probe = None
    if args.match_preflight:
        reference = json.loads((args.match_preflight / "protocol.json").read_text())
        keys = ("seed", "steps", "dataset_manifests", "train_takes", "eval_takes")
        if any(reference[key] != protocol[key] for key in keys):
            raise ValueError("Matched preflight requires the original dataset and sample splits")
        matched_probe = json.loads((args.match_preflight / "preflight.json").read_text())
    if args.arm != "preflight":
        probe_protocol = json.loads((preflight_dir / "protocol.json").read_text())
        if probe_protocol != {**protocol, "arm": "preflight"}:
            raise ValueError("Run protocol differs from its preflight")
    if args.resume_from:
        parent_protocol = json.loads((args.resume_from / "protocol.json").read_text())
        if parent_protocol != protocol:
            differences = sorted(key for key in protocol.keys() | parent_protocol.keys()
                                 if protocol.get(key) != parent_protocol.get(key))
            raise ValueError(f"Continuation differs from original run in: {', '.join(differences)}")
        protocol["steps"] += STEPS
    write_json(args.output / "protocol.json", protocol)
    if args.arm == "preflight":
        preflight(config, args.checkpoint, train_data, domains, args.output, matched_probe)
    else:
        probe = json.loads((preflight_dir / "preflight.json").read_text())
        run(args.arm, config, args.checkpoint, train_data, domains, args.output,
            probe, args.resume_from, args.check_resume)


if __name__ == "__main__":
    main()
