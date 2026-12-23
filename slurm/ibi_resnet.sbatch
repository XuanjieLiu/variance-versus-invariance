#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && "$(hostname -s)" != lo-* ]] || exit 2
cd /home/xuanjie.liu/Projects/variance-versus-invariance
[[ "$1" == "--config" && "$3" == "--name" && "$4" != */* ]] || exit 2
cfg="$2"
run="$4"
export IBI_GIT="$(git rev-parse HEAD)"
export IBI_CONFIG_SHA="$(sha256sum "$cfg" | cut -d' ' -f1)"
echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is) git=$IBI_GIT config=$IBI_CONFIG_SHA run=$run"
trap 'echo "exit_code=$? ended=$(date -Is)"' EXIT
git status --short
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
source /home/xuanjie.liu/miniconda3/etc/profile.d/conda.sh
conda activate xuanjie
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -u -m ibi_resnet.train "$@"
