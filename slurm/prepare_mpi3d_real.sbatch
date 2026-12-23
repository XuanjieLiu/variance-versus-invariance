#!/usr/bin/env bash
#SBATCH --job-name=ibi-mpi3d-real
#SBATCH --partition=ws-ia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" || "$(hostname -s)" == lo-* ]]; then
    echo 'Submit with sbatch on a compute node' >&2
    exit 1
fi
cd /home/xuanjie.liu/Projects/variance-versus-invariance
echo "job=$SLURM_JOB_ID node=$(hostname) revision=$(git rev-parse HEAD) started=$(date -Is)"
source /home/xuanjie.liu/miniconda3/etc/profile.d/conda.sh
conda activate xuanjie
python -u scripts/prepare_mpi3d_real.py "$@"
echo "completed=$(date -Is)"
