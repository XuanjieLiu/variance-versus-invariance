#!/usr/bin/env bash
# Launch the registered matrix exactly once. All Python runs on workers.
set -euo pipefail
cd /home/xuanjie.liu/Projects/variance-versus-invariance
[[ "$(hostname -s)" == lo-* && -z "${SLURM_JOB_ID:-}" ]] || exit 2
case "${1:-}" in --check|--smoke|--submit) mode=$1;; *) exit 2;; esac
batch=slurm_logs/IBI-R18-FT-S1
cfg=configs/hex/resnet18/transfer_s0.yaml
script=slurm/ibi_transfer.sbatch
export IBI_CODE=$(git rev-parse HEAD)
paths=(ibi_resnet "$cfg" dataloader "$script" scripts/submit_slurm.sh scripts/submit_ibi_transfer.sh)
git diff --quiet HEAD -- "${paths[@]}"
fingerprint=$(git ls-tree -r HEAD -- "${paths[@]}" | sha256sum | cut -d' ' -f1)
echo "time=$(date -Is) git=$IBI_CODE code=$fingerprint"
if [[ "$mode" != --check ]]; then
    mkdir -p "$batch"
    exec 9>"$batch/lock"
    flock -n 9 || { echo "Another launcher is active" >&2; exit 1; }
fi
queue=$(squeue --noheader -u "$USER" -o '%i %j %T %R')
echo "$queue"
pending=()
for split in CHECKER REVERSE BALANCED; do
    for arm in FACTORIZED ENTANGLED CONTENT JOINT; do
        id="IBI-R18-FT-$arm-$split-S0"
        run="20261225__$id"
        receipt="$batch/$id.job"
        [[ -s "logs/20261223__IBI-R18-HEX-$arm-S0/complete.json" ]]
        if [[ -f "$receipt" ]]; then
            job=$(cat "$receipt")
            [[ "$job" =~ ^[0-9]+(\;[^[:space:]]+)?$ ]] || { echo "Reconcile $receipt"; exit 1; }
            echo "Recorded $id $job"
            continue
        fi
        if ! grep -F "| $id |" experiment_log/ACTIVE_RUNS.md | grep -Fq 'registered' ||
           grep -Fq "| $id |" experiment_log/ARCHIVE.md ||
           [[ -e "logs/$run" ]] || grep -Fq " ${id,,} " <<< "$queue" ||
           compgen -G "slurm_logs/${id,,}-*.*" >/dev/null; then
            echo "Check prior state for $id" >&2
            exit 1
        fi
        pending+=("$id")
    done
done
echo "Unsubmitted: ${#pending[@]}"
if [[ "$mode" == --check || "${#pending[@]}" == 0 ]]; then exit 0; fi
if [[ "$mode" == --smoke ]]; then
    log=$(mktemp "$batch/smoke.XXXXXXXX")
    echo "Worker output in $log"
    srun -p ws-ia -N 1 --job-name=ibi-ft-smoke --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=00:20:00 \
        bash -lc '
        set -e
        [[ -n "$SLURM_JOB_ID" && "$(hostname -s)" != lo-* ]] || exit 2
        cd /home/xuanjie.liu/Projects/variance-versus-invariance
        echo "job=$SLURM_JOB_ID host=$(hostname) time=$(date -Is)"
        source /home/xuanjie.liu/miniconda3/etc/profile.d/conda.sh
        conda activate xuanjie
        python -u -m ibi_resnet.transfer --smoke --config configs/hex/resnet18/transfer_s0.yaml
    ' > "$log" 2>&1 || { tail -18 "$log"; exit 1; }
    grep -F 'All transfer preflights passed' "$log"
    echo "$fingerprint" > "$batch/verified"
    exit 0
fi
[[ -s "$batch/verified" && "$(cat "$batch/verified")" == "$fingerprint" ]] || {
    echo 'Run --smoke on this revision first' >&2; exit 1; }
for id in "${pending[@]}"; do
    [[ "$(git rev-parse HEAD)" == "$IBI_CODE" ]]
    receipt="$batch/$id.job"
    (set -C; echo "pending $IBI_CODE $(date -Is)" > "$receipt")
    job=$(VVI_JOB_SCRIPT="$script" bash scripts/submit_slurm.sh "$cfg" "20261225__$id" "$id")
    [[ "$job" =~ ^[0-9]+(\;[^[:space:]]+)?$ ]]
    echo "$job" > "$receipt.tmp"
    mv "$receipt.tmp" "$receipt"
    echo "Submitted $id $job"
done
squeue -u "$USER" -o '%i %j %T %R'
