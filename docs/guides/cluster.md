# Running on a GPU cluster

The repository includes three Slurm batch scripts under `scripts/` written for
the project's development cluster (`gpu` partition, `nedc_012`, 4× NVIDIA A40
48 GB). The partition name, `--nodelist`, and GPU type are site-specific —
adjust those `#SBATCH` headers for your own cluster.

---

## Available scripts

| Script | Purpose | Default output |
| --- | --- | --- |
| `scripts/probe.sbatch` | Phase 0f `no-memory` falsification probe on `dev` | `runs/probe-dev-qwen7b/` |
| `scripts/ceiling.sbatch` | `oracle-skills` ceiling at checkpoint 0 on `dev` | `runs/ceiling-oracle-dev/` |
| `scripts/experiment.sbatch` | Phase 5 job array: 5 arms × 3 seeds = 15 cells (`--array=0-14%4`) | `runs/exp/<arm>-s<seed>/` |

All three scripts set `HF_HUB_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, and
`PYTHONPATH="$REPO/src"`, and pass `-u` to `python3` so per-task progress
flushes live to `bench/*.log`.

---

## Submitting jobs

Run from the repository root so `SLURM_SUBMIT_DIR` points at the repo:

```bash
# 1. Floor probe (10-attempt budget)
MAX_STEPS=10 sbatch scripts/probe.sbatch

# 2. Ceiling check
MAX_STEPS=10 sbatch scripts/ceiling.sbatch

# 3. Full Phase 5 array (4 GPUs concurrently)
MAX_STEPS=10 sbatch scripts/experiment.sbatch

# Or run just one arm / subset of array indices
MAX_STEPS=10 sbatch --array=0,3,6,9,12 scripts/experiment.sbatch
```

In `scripts/experiment.sbatch`, the array index maps to `(arm, seed)` via:

```text
ARMS  = (no-memory, recall, skills, skills-no-curation, oracle-skills)
SEEDS = (1, 2, 3)
arm   = ARMS[IDX / 3]
seed  = SEEDS[IDX % 3]
```

For example, `--array=0,3,6,9,12` runs `seed=1` across all five arms.

---

## Monitoring and building the report

```bash
squeue -u "$USER"
tail -f bench/exp-*.log
```

Because `curve.json` is written after every checkpoint, you can inspect partial
curves while a cell is still running. Once cells complete, generate the report
on the login node (CPU only):

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
python -m eda.cli report --runs runs/exp --out runs/report --checkpoint 50
```
