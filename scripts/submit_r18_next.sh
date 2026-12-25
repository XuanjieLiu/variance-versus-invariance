#!/usr/bin/env bash
# Run from the login shell. The GPU smoke is a separate srun preflight on the same revision.
set -euo pipefail
[[ $# == 1 && ( "$1" == --check || "$1" == --submit ) ]] || {
    echo 'Use --check or --submit' >&2; exit 2; }
[[ "$(hostname -s)" == lo-* && -z "${SLURM_JOB_ID:-}" ]] || exit 2
cd /home/xuanjie.liu/Projects/variance-versus-invariance
mode=$1
batch=slurm_logs/IBI-R18-NEXT-S1
base=configs/hex/resnet18
script=slurm/r18_next.sbatch
IBI_CODE=$(git rev-parse HEAD)
export IBI_CODE
if [[ "$mode" == --submit ]]; then
    mkdir -p "$batch"
    exec 9>"$batch/lock"
    flock -n 9 || { echo "Another launcher is active" >&2; exit 1; }
fi
echo "time=$(date -Is) git=$IBI_CODE host=$(hostname)"
git diff --exit-code "$IBI_CODE" -- ibi_resnet dataloader "$base" "$script" scripts/submit_{slurm,r18_next}.sh
[[ -s ../data/HexDigitsV2/manifest.json && -f experiment_log/ARCHIVE.md ]]
queue=$(squeue --noheader -u "$USER" -o '%i %j %T %R')
echo "$queue"
df -h . ../data
arms=(FACTORIZED ENTANGLED)
splits=(CHECKER REVERSE BALANCED)
for arm in "${arms[@]}"; do
    [[ -s "logs/20261223__IBI-R18-HEX-$arm-S0/complete.json" && -s "$base/${arm,,}_s0.yaml" ]]
done
[[ -s "$base/transfer_s0.yaml" ]]
ids=()
source_pair() {
    local arm
    for arm in "${arms[@]}"; do ids+=("IBI-R18-HEX-$arm-S$1"); done
}
ft_pair() {
    local arm
    for arm in "${arms[@]}"; do ids+=("IBI-R18-FT-$arm-$1-$2-S$3"); done
}
for i in 0 1 2; do
    split=${splits[i]}
    ft_pair "$split" STATS 0
    source_pair "$((i + 1))"
    ft_pair "$split" AFFINE 0
    ft_pair "$split" BOTH 0
done
for seed in 1 2 3; do
    for split in "${splits[@]}"; do ft_pair "$split" STANDARD "$seed"; done
done
[[ "${#ids[@]}" == 42 ]]
pending=()
for id in "${ids[@]}"; do
    receipt="$batch/$id.job"
    if [[ -e "$receipt" ]]; then
        job=$(cat "$receipt")
        [[ "$job" =~ ^[0-9]+(\;[^[:space:]]+)?$ ]] || {
            echo "Uncertain receipt, reconcile against sacct before retrying: $receipt" >&2; exit 1; }
        echo "Recorded $id $job"
        continue
    fi
    run="20261225__$id"
    if ! awk -v id="$id" -v run="$run" '
            $1 == "|" && $2 == id && $3 == "|" { n++; if (index($0, run)) found++ }
            END {exit !(n == 1 && found == 1)}' experiment_log/ACTIVE_RUNS.md ||
        grep -Fq "| $id |" experiment_log/ARCHIVE.md ||
        [[ -e "logs/$run" ]] || grep -Fq " ${id,,} " <<< "$queue" ||
        compgen -G "slurm_logs/${id,,}-*.*" >/dev/null; then
        echo "Check prior state or registration for $id" >&2
        exit 1
    fi
    pending+=("$id")
done
echo "Unsubmitted: ${#pending[@]} / ${#ids[@]}"
[[ "$mode" == --submit && "${#pending[@]}" != 0 ]] || exit 0

for id in "${pending[@]}"; do
    [[ "$(git rev-parse HEAD)" == "$IBI_CODE" ]]
    IFS=- read -r _ _ kind arm _ <<< "$id"
    cfg="$base/transfer_s0.yaml"
    limit=08:00:00
    dependency=
    if [[ "$kind" == HEX ]]; then
        cfg="$base/${arm,,}_s0.yaml"
        limit=24:00:00
    elif [[ "$id" == *-STANDARD-* ]]; then
        parent="IBI-R18-HEX-$arm-${id##*-}"
        parent_job=$(cat "$batch/$parent.job")
        dependency="afterok:${parent_job%%;*}"
    fi
    receipt="$batch/$id.job"
    (set -C; echo "pending $IBI_CODE $(date -Is) $dependency" > "$receipt")
    if ! job=$(VVI_JOB_SCRIPT="$script" VVI_TIME="$limit" VVI_DEPENDENCY="$dependency" \
            bash scripts/submit_slurm.sh "$cfg" "20261225__$id" "$id" 2>"$receipt.stderr"); then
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
