#!/bin/bash
#SBATCH --job-name=eda-ceiling
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=12
#SBATCH --output=bench/ceiling-%j.log
#
# The ceiling measurement. Runs the oracle-skills arm -- a hand-written, known
# correct library available from task 0 -- over the same dev split and the same
# step budget as the no-memory probe.
#
# This is the one comparison that does not depend on the agent being able to
# bootstrap a library, and it separates two failures that look identical in a
# flat curve: "our abstraction produces bad skills" from "skills do not pay on
# this environment". The checkpoint-0 probe runs before any stream task, so the
# library is exactly the oracle.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"
export PYTHONPATH="$REPO/src" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date)"
python3 -u -m eda.cli run --arm oracle-skills --seed 1 --backend hf \
    --max-steps "${MAX_STEPS:-10}" --checkpoints 0 --stream-limit 1 \
    --probe-split dev --out "runs/ceiling-oracle-dev" "$@"
echo "done $(date)"
