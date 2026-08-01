#!/bin/bash
#SBATCH --job-name=eda-exp
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=12
#SBATCH --output=bench/exp-%A_%a.log
#SBATCH --array=0-14%4
#
# Phase 5: the full experiment. One array task per (arm, ordering) cell, four
# at a time across the node's four A40s.
#
#   sbatch scripts/experiment.sbatch
#   sbatch --array=0-2 scripts/experiment.sbatch     # just the no-memory floor
#
# The no-memory and oracle-skills arms re-run the probe at every checkpoint even
# though nothing about them changes between checkpoints. That is deliberate and
# not waste: their "curve" is the noise band. Any wiggle in them is run-to-run
# variance from sampled retries, and a skills curve that moves less than that
# band has not shown anything.

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -d "$REPO/src/eda" ]; then
    echo "FATAL: $REPO does not look like the repo root (no src/eda)" >&2
    exit 1
fi
cd "$REPO"

export PYTHONPATH="$REPO/src"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

ARMS=(no-memory recall skills skills-no-curation oracle-skills)
SEEDS=(1 2 3)

IDX="${SLURM_ARRAY_TASK_ID:-0}"
ARM="${ARMS[$((IDX / ${#SEEDS[@]}))]}"
SEED="${SEEDS[$((IDX % ${#SEEDS[@]}))]}"

OUT="runs/exp/${ARM}-s${SEED}"
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} cell=${IDX} arm=${ARM} seed=${SEED}"
echo "out=${OUT}  start=$(date)"

python3 -u -m eda.cli run \
    --arm "$ARM" \
    --seed "$SEED" \
    --backend hf \
    --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --max-steps "${MAX_STEPS:-6}" \
    --out "$OUT" \
    "$@"

echo "done $(date)"
