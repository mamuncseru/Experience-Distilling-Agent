#!/bin/bash
#SBATCH --job-name=eda-probe
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/probe-%j.log
#
# Phase 0 falsification probe.
#
# Measures the no-memory agent's success on the dev split. If Qwen2.5-Coder-7B
# already solves the hard tier, the environment has no headroom, no skill
# library could demonstrate anything on it, and the tiers get retuned before
# anything else is built.
#
#   sbatch scripts/probe.sbatch [--split dev] [--max-steps 6] [--limit 0]

set -euo pipefail

# Slurm copies the batch script into its spool directory before running it, so
# $BASH_SOURCE does NOT point into the repo here. SLURM_SUBMIT_DIR is the
# directory sbatch was invoked from, which is the repo root.
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ ! -d "$REPO/src/eda" ]; then
    echo "FATAL: $REPO does not look like the repo root (no src/eda)" >&2
    exit 1
fi
cd "$REPO"

export PYTHONPATH="$REPO/src"
export HF_HUB_OFFLINE=1           # the model is already in the local cache
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

echo "node=$(hostname)  job=${SLURM_JOB_ID:-none}  $(date)"
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# -u so per-task progress reaches the log live; without it stdout is
# block-buffered to the file and the run looks hung for its whole duration.
python3 -u -m eda.cli probe \
    --backend hf \
    --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --split "${SPLIT:-dev}" \
    --max-steps "${MAX_STEPS:-6}" \
    --temperature 0.0 \
    --out "runs/probe-dev-qwen7b" \
    "$@"

echo "done $(date)"
