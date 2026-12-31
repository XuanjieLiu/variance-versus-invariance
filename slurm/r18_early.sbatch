#!/usr/bin/env bash
#SBATCH --exclude=ws-l3-013
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && "$(hostname -s)" != lo-* ]] || exit 2
cd /home/xuanjie.liu/Projects/variance-versus-invariance
[[ $# == 4 && "$1" == --config && "$3" == --name && "$4" != */* ]] || exit 2
IBI_GIT=$(git rev-parse HEAD)
IBI_CONFIG_SHA=$(sha256sum "$2" | cut -d' ' -f1)
export IBI_GIT IBI_CONFIG_SHA
echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is) git=$IBI_GIT submitted=$IBI_CODE template=$IBI_CONFIG_SHA run=$4"
trap 'echo "exit_code=$? ended=$(date -Is)"' EXIT
git diff --exit-code "$IBI_CODE" -- ibi_resnet configs/hex/resnet18 dataloader slurm/r18_early.sbatch
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
source /home/xuanjie.liu/miniconda3/etc/profile.d/conda.sh
conda activate xuanjie
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u -m ibi_resnet.early_batch "$@"
