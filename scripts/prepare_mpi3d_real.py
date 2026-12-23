"""Stage MPI3D's physical simple shapes, verify them and index without copying RGB."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import zipfile
import zlib

import numpy as np


REV = "e98489904d9f54e81b51fbb6e0951c39a29680de"
FILENAME = "mpi3d_real.npz"
URL = f"https://huggingface.co/datasets/waleedgondal/mpi3d/resolve/{REV}/{FILENAME}"
SIZE = 12_740_198_762
SHA256 = "e7d8f6082db96468f2984ff2e56d7429b6cee03ad63ffc89a01ad0063b16ee74"
FACTORS = {
    "object_color": ["white", "green", "red", "blue", "brown", "olive"],
    "object_shape": ["cone", "cube", "cylinder", "hexagonal", "pyramid", "sphere"],
    "object_size": ["small", "large"],
    "camera_height": ["top", "center", "bottom"],
    "background_color": ["purple", "sea green", "salmon"],
    "horizontal_axis": list(range(40)),
    "vertical_axis": list(range(40)),
}
DIMS = tuple(map(len, FACTORS.values()))
N = int(np.prod(DIMS))
SHAPE = (N, 64, 64, 3)


def fetch(part):
    """One writer. A repeated invocation continues a previously interrupted transfer."""
    for attempt in range(1, 7):
        done = part.stat().st_size if part.exists() else 0
        if done == SIZE:
            return
        if done > SIZE or shutil.disk_usage(part.parent).free < SIZE - done + 32 * 1024**2:
            raise RuntimeError(f"Check partial size ({done}) and available storage in {part.parent}")
        print(f"Download attempt={attempt} offset={done} total={SIZE}", flush=True)
        result = subprocess.run([
            "curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
            "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120",
            "--continue-at", "-", "--output", str(part), URL,
        ])
        if part.exists() and part.stat().st_size == SIZE:
            return
        print(f"Incomplete transfer curl={result.returncode}", flush=True)
        if attempt < 6:
            time.sleep(5 * attempt)
    raise RuntimeError(f"Download incomplete. Resume from {part}")


def inspect_archive(path):
    """Verify SHA-256 and the member CRC in a single sequential pass over storage."""
    if path.stat().st_size != SIZE:
        raise ValueError(f"Incorrect file size for {path}, expected {SIZE} bytes")
    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo("images.npy")
        if member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1:
            raise ValueError("Expected uncompressed, unencrypted images.npy")
        with archive.open(member) as stream:
            version = np.lib.format.read_magic(stream)
            reader = {(1, 0): np.lib.format.read_array_header_1_0,
                      (2, 0): np.lib.format.read_array_header_2_0}[version]
            shape, fortran, dtype = reader(stream)
            header_size = stream.tell()
        if (dtype != np.uint8 or fortran or shape not in (SHAPE, DIMS + SHAPE[1:])
                or member.file_size != header_size + int(np.prod(SHAPE))):
            raise ValueError(f"Unexpected MPI3D RGB layout {shape} {dtype} fortran={fortran}")
    sha, crc = hashlib.sha256(), 0
    with path.open("rb") as data:
        data.seek(member.header_offset)
        header = data.read(30)
        if not header.startswith(b"PK\x03\x04"):
            raise ValueError("Invalid ZIP local header")
        start = data.tell() + sum(struct.unpack_from("<HH", header, 26))
        end = start + member.file_size
        data.seek(0)
        while data.tell() < SIZE:
            pos = data.tell()
            block = data.read(8 * 1024**2)
            if not block:
                raise EOFError(path)
            sha.update(block)
            if pos < end and data.tell() > start:
                crc = zlib.crc32(memoryview(block)[max(0, start - pos):end - pos], crc)
    if sha.hexdigest() != SHA256 or crc != member.CRC:
        raise ValueError(f"Failed MPI3D integrity verification sha256={sha.hexdigest()} crc32={crc:08x}")
    offset = start + header_size
    images = np.memmap(path, mode="r", dtype=np.uint8, offset=offset, shape=SHAPE)
    samples = images[np.array([0, N // 2, N - 1])]
    if np.any(samples.max(axis=(1, 2, 3)) == samples.min(axis=(1, 2, 3))):
        raise ValueError("Uniform image in sample check")
    return {"member": member.filename, "crc32": f"{crc:08x}", "dtype": "uint8",
            "member_shape": shape, "shape": SHAPE, "offset_bytes": offset,
            "sample_indices": [0, N // 2, N - 1],
            "sample_rgb_mean": samples.mean(axis=(1, 2)).round(3).tolist()}


def publish(path, target):
    """Publish exact bytes on the same filesystem without replacing existing files."""
    try:
        os.link(path, target)
    except FileExistsError:
        if path.read_bytes() != target.read_bytes():
            raise ValueError(f"Conflicting existing index or manifest at {target}") from None


def prepare(root, archive=None, offline=False):
    final = root / FILENAME
    part = root / (FILENAME + ".part")
    if part.is_symlink() or final.is_symlink():
        raise ValueError("Refusing to write through archive symlinks. Use --archive for an existing file")
    source = archive or (final if final.exists() else part)
    if not archive and source == part and not offline:
        fetch(part)
    print(f"Validating {source}", flush=True)
    details = inspect_archive(source)
    if source == part:
        os.link(part, final)
        part.unlink()
        source = final
    labels = np.empty((N, len(DIMS)), dtype=np.uint8)
    ids = np.arange(N)
    for col, size in enumerate(DIMS):
        labels[:, col] = (ids // int(np.prod(DIMS[col + 1:]))) % size
    if not np.array_equal(np.ravel_multi_index(labels.T, DIMS), ids):
        raise ValueError("Factor index round-trip failed")
    with tempfile.TemporaryDirectory(dir=root, prefix=".index-") as tmp:
        index = Path(tmp) / "factors.npy"
        np.save(index, labels, allow_pickle=False)
        publish(index, root / index.name)
        meta = {
            "dataset": "mpi3d_real", "official_reference": "https://github.com/rr-learning/disentanglement_dataset",
            "url": URL, "revision": REV, "path": str(source.resolve()), "size_bytes": SIZE,
            "sha256": SHA256, "images": details, "factor_names": list(FACTORS),
            "factor_sizes": DIMS, "factor_values": FACTORS, "order": "C", "split": None,
            "index": index.name, "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        }
        ready = Path(tmp) / "READY.json"
        ready.write_text(json.dumps(meta, indent=2) + "\n")
        publish(ready, root / ready.name)
    print(f"Verified {N} RGB images sha256={SHA256} manifest={root / 'READY.json'}")


if __name__ == "__main__":
    if socket.gethostname().split(".")[0].startswith("lo-"):
        raise SystemExit("Submit slurm/prepare_mpi3d_real.sbatch on a compute node")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("../data/MPI3D-Real"))
    ap.add_argument("--archive", type=Path, help="Validate and index an existing archive in place")
    ap.add_argument("--offline", action="store_true", help="Require the local final or complete .part file")
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.output.resolve(), args.archive.resolve() if args.archive else None, args.offline)
