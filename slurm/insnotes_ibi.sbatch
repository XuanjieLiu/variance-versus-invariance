#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run this script as a Slurm job.}"
: "${VVI_INSNOTES_IBI_MODE:?Select the InsNotes IBI stage.}"
repo="$HOME/Projects/variance-versus-invariance"
source_run="$repo/logs/20261124-1523__VVI-INSNOTES-UPSTREAM-STFT-K12"
capsule="$source_run/reproduction"
data="$repo/../data/InsNotesUpstreamSTFTIBIStylesV1"

[[ "$1" == --config && "$2" == cfg_v3_insnotes.yaml && "$3" == --name ]]
[[ -n "$4" && "$4" != */* ]]
run="$repo/logs/$4"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate xuanjie
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export PATH="$HOME/miniconda3/envs/v3_audio_tools/bin:$PATH"
py="$capsule/venv/bin/python"
cd "$capsule/upstream"
test "$(git rev-parse HEAD)" = bbbc7c9c26bda7170612814a407b76633cd22875
git diff --exit-code
cmp "$capsule/dataset_manifest.json" "$repo/../data/InsNotesUpstreamSTFTV1/manifest.json"
if [[ "$VVI_INSNOTES_IBI_MODE" == prep ]]; then
    srun --ntasks=1 "$py" "$repo/scripts/prepare_insnotes_ibi.py" "$data" "$capsule/dataset_manifest.json"
elif [[ "$VVI_INSNOTES_IBI_MODE" == report ]]; then
    srun --ntasks=1 "$py" "$repo/scripts/plot_insnotes_ibi_continuation.py" "$run"
elif [[ "$VVI_INSNOTES_IBI_MODE" == compare-source ]]; then
    srun --ntasks=1 "$py" "$repo/scripts/compare_insnotes_ibi_sources.py" "$run" "$VVI_INSNOTES_IBI_COMPARE_STEPS"
else
    test -s "$data/manifest.json"
    args=()
    if [[ -n "${VVI_INSNOTES_IBI_PARENT:-}" ]]; then
        args+=(--resume-from "$repo/logs/$VVI_INSNOTES_IBI_PARENT")
    fi
    if [[ -n "${VVI_INSNOTES_IBI_PREFLIGHT:-}" ]]; then
        args+=(--preflight-dir "$repo/logs/$VVI_INSNOTES_IBI_PREFLIGHT")
    fi
    if [[ -n "${VVI_INSNOTES_IBI_MATCH_PREFLIGHT:-}" ]]; then
        args+=(--match-preflight "$repo/logs/$VVI_INSNOTES_IBI_MATCH_PREFLIGHT")
    fi
    checkpoint="$repo/logs/${VVI_INSNOTES_IBI_CHECKPOINT:-${source_run##*/}/cp_epoch7567.pt}"
    srun --ntasks=1 "$py" "$repo/scripts/run_insnotes_ibi.py" "$VVI_INSNOTES_IBI_MODE" \
        "$checkpoint" "$repo/../data/InsNotesUpstreamSTFTV1" "$data" "$run" "${args[@]}"
fi
