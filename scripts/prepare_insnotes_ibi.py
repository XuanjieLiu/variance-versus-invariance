"""Build the new-instrument log-STFT dataset in the pinned upstream checkout."""

import argparse
import json
import os
from pathlib import Path
import random
import runpy
import sys
import tempfile

import numpy as np

from run_insnotes_upstream import sha256_file, write_json


PROGRAMS = (0, 4, 73, 78)
FIRST_OOD_STYLE = 12
SEED = 20261129


def run_upstream(module, *args):
    random.seed(SEED)
    np.random.seed(SEED)
    sys.argv = [module, *map(str, args)]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run through Slurm")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("source_manifest", type=Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    source = json.loads(args.source_manifest.read_text())
    if sha256_file(Path("dataset/insnotes/soundfonts/FluidR3_GM.sf2")) != source["soundfont_sha256"]:
        raise ValueError("SoundFont differs from source")
    source_hashes = {entry["sha256"] for entry in source["files"]}
    sys.path.insert(0, str(Path.cwd()))
    from dataset.insnotes.gen_midi import gen_dataset_midi

    with tempfile.TemporaryDirectory(prefix=".insnotes-ibi-", dir=destination.parent) as temp:
        work = Path(temp)
        midi, wav, stft, output = (work / name for name in ("midi", "wav", "stft", "dataset"))
        np.random.seed(SEED)
        gen_dataset_midi(str(midi), ins_list=list(PROGRAMS), n_per_ins=100)
        run_upstream("dataset.insnotes.render_audio", "--data_dir", midi, "--save_dir", wav)
        run_upstream("dataset.insnotes.audio_feature_extraction", "--data_dir", wav, "--save_dir", stft)
        for split in ("train", "val", "test"):
            (output / split).mkdir(parents=True)
        records, hashes = [], set()
        for local, program in enumerate(PROGRAMS):
            order = np.random.default_rng(np.random.SeedSequence([SEED, program])).permutation(100)
            for i, take in enumerate(order):
                split = "val" if i < 10 else "test" if i < 20 else "train"
                name = f"ins{FIRST_OOD_STYLE + local:02}_{take:02}.npy"
                path = stft / f"ins{local:02}_{take:02}.npy"
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if array.ndim != 2 or array.shape[0] != 513 or array.shape[1] < 3959 or not np.isfinite(array).all():
                    raise ValueError(f"Invalid recording {path}: {array.shape}")
                digest = sha256_file(path)
                if digest in hashes or digest in source_hashes:
                    raise ValueError(f"Duplicate features: {path}")
                hashes.add(digest)
                path.rename(output / split / name)
                records.append({"path": f"{split}/{name}", "sha256": digest,
                                "program": program, "shape": list(array.shape)})
        write_json(output / "manifest.json", {
            "dataset": destination.name, "generation_seed": SEED,
            "upstream_revision": source["upstream_revision"],
            "soundfont_sha256": source["soundfont_sha256"],
            "style_ids": dict(zip(range(FIRST_OOD_STYLE, FIRST_OOD_STYLE + len(PROGRAMS)), PROGRAMS)),
            "split_recordings_per_style": {"train": 80, "val": 10, "test": 10},
            "files": records,
        })
        output.rename(destination)
    print(f"IBI_STFT_DATA_READY {destination}", flush=True)


if __name__ == "__main__":
    main()
