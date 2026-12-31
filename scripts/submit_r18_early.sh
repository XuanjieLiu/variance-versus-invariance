#!/usr/bin/env bash
# Run from the login shell. The GPU smoke is a separate srun preflight on the same revision.
set -euo pipefail
[[ $# == 1 && ( "$1" == --check || "$1" == --submit ) ]] || {
    echo 'Use --check or --submit' >&2; exit 2; }
[[ "$(hostname -s)" == lo-* && -z "${SLURM_JOB_ID:-}" ]] || exit 2
cd /home/xuanjie.liu/Projects/variance-versus-invariance
mode=$1
batch=slurm_logs/IBI-R18-EARLY-S1
base=configs/hex/resnet18
script=slurm/r18_early.sbatch
IBI_CODE=$(git rev-parse HEAD)
export IBI_CODE
if [[ "$mode" == --submit ]]; then
    mkdir -p "$batch"
    exec 9>"$batch/lock"
    flock -n 9 || { echo "Another launcher is active" >&2; exit 1; }
fi
echo "time=$(date -Is) git=$IBI_CODE host=$(hostname)"
git diff --exit-code "$IBI_CODE" -- ibi_resnet dataloader "$base" "$script" scripts/submit_{slurm,r18_early}.sh
[[ -s ../data/HexDigitsV2/manifest.json && -f experiment_log/ARCHIVE.md ]]
queue=$(squeue --noheader -u "$USER" -o '%i %j %T %R')
echo "$queue"
df -h . ../data
cfg="$base/early.yaml"
[[ -s "$cfg" && -s ../data/HexDigitsV2NewContent/manifest.json && -s ../data/HexDigitsV2OODColors/manifest.json ]]
# Start a matched pair, recover the missing epoch-50 transfers, then fill the grid.
ids=(IBI-R18-EARLY-F-T1-S1 IBI-R18-EARLY-E-T1-S1)
for step in 125000 1 10 25 50 100; do
    tag=EARLY
    if (( step == 125000 )); then tag=RETRY; fi
    for seed in 1 2 3; do
        for arm in F E; do
            if (( step == 1 && seed == 1 )); then continue; fi
            if (( step == 125000 && seed == 1 )) && [[ "$arm" == F ]]; then continue; fi
            ids+=("IBI-R18-$tag-$arm-T$step-S$seed")
        done
        for source in FACTORIZED ENTANGLED; do
            src="logs/20261225__IBI-R18-HEX-$source-S$seed"
            [[ -s "$src/complete.json" && -s "$src/snapshots/$(printf 'step_%07d.pt' "$step")" ]]
        done
    done
done
[[ "${#ids[@]}" == 35 ]]
pending=()
for id in "${ids[@]}"; do
    receipt="$batch/$id.job"
    if [[ -e "$receipt" ]]; then
        job=$(cat "$receipt")
        [[ "$job" =~ ^[0-9]+(\;[^[:space:]]+)?$ ]] || {
            echo "Uncertain receipt: $receipt" >&2; exit 1; }
        echo "Recorded $id $job"
        continue
    fi
    if grep -Fq " ${id,,} " <<< "$queue" || compgen -G "slurm_logs/${id,,}-*.*" >/dev/null; then
        echo "Prior submission without receipt: $id" >&2; exit 1
    fi
    for dir in CHAR COLOR; do
        for split in BALANCED CHECKER REVERSE; do
            child="$id-$dir-$split"
            if [[ "$id" == IBI-R18-RETRY-* ]]; then
                old=${child/-RETRY-/-AGE-}
                old_parent=${id/-RETRY-/-AGE-}
                if [[ -e "logs/20261229__$old/complete.json" ]] ||
                    grep -Fq " ${old_parent,,} " <<< "$queue"; then
                    echo "Prior run still active or already complete: $old" >&2; exit 1
                fi
            fi
            [[ "$(grep -Fc "| $child |" experiment_log/ACTIVE_RUNS.md)" == 1 ]]
            if ! grep -Fq "20261231__$child |" experiment_log/ACTIVE_RUNS.md ||
                grep -Fq "| $child |" experiment_log/ARCHIVE.md || [[ -e "logs/20261231__$child" ]]; then
                echo "Check registration or prior state: $child" >&2; exit 1
            fi
        done
    done
    pending+=("$id")
done
echo "Unsubmitted: ${#pending[@]} / ${#ids[@]}"
[[ "$mode" == --submit && "${#pending[@]}" != 0 ]] || exit 0
for id in "${pending[@]}"; do
    [[ "$(git rev-parse HEAD)" == "$IBI_CODE" ]]
    dependency=
    limit=08:00:00
    receipt="$batch/$id.job"
    (set -C; echo "pending $IBI_CODE $(date -Is) $dependency" > "$receipt")
    if ! job=$(VVI_JOB_SCRIPT="$script" VVI_TIME="$limit" VVI_DEPENDENCY="$dependency" \
            bash scripts/submit_slurm.sh "$cfg" "20261231__$id" "$id" 2>"$receipt.stderr"); then
        cat "$receipt.stderr" >&2
        if [[ -z "$job" ]] && grep -Eiq 'Batch job submission failed:.*(accounting/QOS policy|submit job limit|job submission limit|MaxSubmitJob)' "$receipt.stderr"; then
            mv "$receipt" "$receipt.rejected"
            echo "Limit reached at $id. Recheck queue, then rerun --submit to continue." >&2
            exit 75
        fi
        echo "Reconcile $receipt before resubmitting" >&2
        exit 1
    fi
    cat "$receipt.stderr" >&2
    [[ "$job" =~ ^[0-9]+(\;[^[:space:]]+)?$ ]] || {
        echo "Unexpected reply '$job', reconcile $receipt" >&2; exit 1; }
    echo "$job" > "$receipt.tmp"
    mv "$receipt.tmp" "$receipt"
    echo "Submitted $id $job ${dependency:-independent}"
done
squeue -u "$USER" -o '%i %j %T %R'
