# MPI3D-Real data for IBI

Use the **physical simple-shape** dataset `mpi3d_real.npz`. Gondal et al.
describe the capture setup in their [NeurIPS 2019 paper](https://proceedings.neurips.cc/paper/2019/file/d97d404b6119214e4a7018391195240a-Paper.pdf).
The [authors' repository](https://github.com/rr-learning/disentanglement_dataset)
links the [pinned public archive](https://huggingface.co/datasets/waleedgondal/mpi3d/blob/e98489904d9f54e81b51fbb6e0951c39a29680de/mpi3d_real.npz).
The real, realistic and toy archives have the same byte count. Check the
LFS SHA-256 before trusting a staged copy.

| Property | Value |
|---|---|
| Revision | `e98489904d9f54e81b51fbb6e0951c39a29680de` |
| Bytes | 12,740,198,762 |
| SHA-256 | `e7d8f6082db96468f2984ff2e56d7429b6cee03ad63ffc89a01ad0063b16ee74` |
| RGB data | 1,036,800 images × 64 × 64 × 3, uint8 |
| Factor order | object color, object shape, object size, camera height, background color, horizontal axis, vertical axis |
| Cardinalities | 6 × 6 × 2 × 3 × 3 × 40 × 40 |

## Staging

After pushing the local implementation and pulling it on student-lab, check
the queue and any existing files. These commands run from the login shell.

```bash
cd /home/xuanjie.liu/Projects/variance-versus-invariance
squeue -u "$USER"
ls -lh ../data/MPI3D-Real
mkdir -p slurm_logs
sbatch --parsable slurm/prepare_mpi3d_real.sbatch
```

Submit only one staging job at a time. The CPU job runs the preparation on a
compute node in `xuanjie`. It requests 4 GiB of RAM, two cores and four hours.
The staging directory is `/home/xuanjie.liu/Projects/data/MPI3D-Real/`.
The job resumes the partial download from `mpi3d_real.npz.part`, verifies
the SHA-256 and ZIP member CRC, checks the NPY header, samples three real RGB
images, and checks all seven factor labels against every row index. Only a
verified partial download is promoted to the final filename. Rerunning the
same command verifies an already staged file without downloading it again.

If a complete file already exists elsewhere, append
`--archive /absolute/path/to/mpi3d_real.npz` to the submission command.
This indexes the file in place. To verify a complete staged file without
network access, append `--offline`. Existing conflicting files are preserved
for inspection. A failed verification is a blocker for downstream training.

Check `slurm_logs/ibi-mpi3d-real-<job>.out` for the verified count and
completion line. The staging directory contains `READY.json` with source
identity, sample RGB means, byte offset and factor metadata, and a
`factors.npy` array of shape (1,036,800, 7) with uint8 indices in the
published C order. The index takes about 7 MB. No duplicate RGB array,
model weights or experiment splits are generated. Register any held-out
factor combinations and sample partitions separately before training.

## Memory-mapped access

Use the following inside a Slurm compute job. Both arrays are read-only.

```python
from pathlib import Path
import json
import numpy as np

root = Path("/home/xuanjie.liu/Projects/data/MPI3D-Real")
meta = json.loads((root / "READY.json").read_text())
layout = meta["images"]
images = np.memmap(meta["path"], dtype=layout["dtype"], mode="r",
                   offset=layout["offset_bytes"], shape=tuple(layout["shape"]))
factors = np.load(root / meta["index"], mmap_mode="r", allow_pickle=False)
assert len(images) == len(factors) == 1_036_800
```
