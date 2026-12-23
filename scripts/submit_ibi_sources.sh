#!/usr/bin/env bash
# The four registered source trajectories only. No OOD training, retries or cleanup.
set -euo pipefail
cd /home/xuanjie.liu/Projects/variance-versus-invariance
case "${1:-}" in
    --check|--submit) mode="$1" ;;
    *) echo 'Use --check or --submit' >&2; exit 2 ;;
esac
if [[ "$(hostname -s)" != lo-* || -n "${SLURM_JOB_ID:-}" ]]; then
    echo 'Run the launcher from the student-lab login shell' >&2
    exit 2
fi
arms=(factorized entangled content joint)
batch=slurm_logs/IBI-R18-HEX-S1
ref=$(git rev-parse HEAD)
echo "host=$(hostname) time=$(date '+%Y-%m-%dT%H:%M:%S%z') git=$ref"
tracked=(ibi_resnet configs/hex/resnet18 slurm/ibi_resnet.sbatch scripts/submit_slurm.sh scripts/submit_ibi_sources.sh dataloader/hex_digits_dataloader.py)
git diff --quiet HEAD -- "${tracked[@]}"
[[ -f ../data/HexDigitsV2/manifest.json && -f experiment_log/ARCHIVE.md ]]
df -h . ../data
if [[ "$mode" == --submit ]]; then
    mkdir -p "$batch"
    exec 9>"$batch/lock"
    flock -n 9 || { echo "Another launcher is active" >&2; exit 1; }
fi

check_queue() {
    queue=$(squeue --noheader -u "$USER" -o '%i %j %T %R')
    printf '%s\n' "$queue"
}

# Exit 0 if this arm has already been recorded, 1 only for a clean new arm.
is_submitted() {
    arm=$1
    id="IBI-R18-HEX-$(printf %s "$arm" | tr '[:lower:]' '[:upper:]')-S0"
    job_name="ibi-r18-hex-$arm-s0"
    run="20261223__$id"
    cfg="configs/hex/resnet18/${arm}_s0.yaml"
    receipt="$batch/$id.job"
    if [[ -f "$receipt" ]]; then
        saved=$(cat "$receipt") || exit 1
        if [[ "$saved" =~ ^[0-9]+(\;[^[:space:]]+)?$ ]]; then
            echo "Recorded $id $saved"
            return 0
        fi
        echo "Uncertain receipt for $id, reconcile with sacct before retrying" >&2
        exit 1
    fi
    if [[ ! -f "$cfg" || -e "logs/$run" ]] ||
       ! grep -F "| $id |" experiment_log/ACTIVE_RUNS.md | grep -Fq 'registered · awaiting Slurm preflight' ||
       grep -Fq "| $id |" experiment_log/ARCHIVE.md ||
       grep -Fq " $job_name " <<< "$queue" ||
       compgen -G "slurm_logs/$job_name-*.*" >/dev/null; then
        echo "Check registration, logs and queue for $id before continuing" >&2
        exit 1
    fi
    echo "Ready for preflight $id"
    return 1
}

check_queue
pending=()
for a in "${arms[@]}"; do
    if ! is_submitted "$a"; then pending+=("$a"); fi
done
[[ "$mode" == --submit && "${#pending[@]}" != 0 ]] || exit 0
if grep -Fq " ibi-hex-smoke " <<< "$queue"; then
    echo "Existing preflight in queue" >&2
    exit 1
fi
smoke_log=$(mktemp "$batch/preflight.XXXXXXXX")
echo "Worker output in $smoke_log"
srun -p ws-ia -N 1 --job-name=ibi-hex-smoke --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=00:20:00 \
    bash -lc '
        set -e
        [[ -n "$SLURM_JOB_ID" && "$(hostname -s)" != lo-* ]] || exit 2
        source /home/xuanjie.liu/miniconda3/etc/profile.d/conda.sh
        conda activate xuanjie
        cd /home/xuanjie.liu/Projects/variance-versus-invariance
        python -u -m ibi_resnet.smoke
    ' > "$smoke_log" 2>&1 || { tail -30 "$smoke_log"; exit 1; }
grep -F 'All 4 preflights passed' "$smoke_log"
check_queue
for a in "${pending[@]}"; do
    if is_submitted "$a"; then continue; fi
    [[ "$(git rev-parse HEAD)" == "$ref" ]]
    git diff --quiet HEAD -- "${tracked[@]}"
    # A disconnect after sbatch but before recording the ID must fail closed.
    (set -C; printf 'pending %s %s\n' "$ref" "$(date '+%Y-%m-%dT%H:%M:%S%z')" > "$receipt")
    job=$(VVI_TIME=24:00:00 VVI_JOB_SCRIPT=slurm/ibi_resnet.sbatch \
        bash scripts/submit_slurm.sh "$cfg" "$run" "$id")
    [[ "$job" =~ ^[0-9]+(\;[^[:space:]]+)?$ ]]
    printf '%s\n' "$job" > "$receipt.tmp"
    mv "$receipt.tmp" "$receipt"
    echo "Submitted $id $job"
done
check_queue
