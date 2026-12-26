# End-to-End Guide

The project runs as a staged pipeline behind one CLI (`python -m eda.cli`).
Every stage writes JSON and JSONL artifacts under `runs/`, and the final report
derives its tables and findings directly from those files.

```mermaid
flowchart LR
  A["eda.cli probe --backend reference<br/>Harness sanity check"] --> B["eda.cli probe --backend hf<br/>Phase 0f floor (dev)"]
  B --> C["eda.cli run --arm oracle-skills<br/>Ceiling check (dev)"]
  C --> D["eda.cli run --arm ... --seed N<br/>Phase 5 cells (stream + frozen probe)"]
  D --> E["eda.cli report<br/>Phase 6 & 8 analysis + report"]
```

| Stage | Command | Output | Needs |
| --- | --- | --- | --- |
| Test suite | `pytest` | 199 unit & contract tests | CPU, ~15 s |
| Harness check | `python -m eda.cli probe --backend reference --split dev` | `runs/probe-dev-reference/` | CPU, seconds |
| Falsification probe (floor) | `python -m eda.cli probe --backend hf --split dev --max-steps 10` | `runs/probe-dev-hf/` | 1 GPU |
| Ceiling measurement | `python -m eda.cli run --arm oracle-skills --probe-split dev --checkpoints 0 --stream-limit 1` | `runs/ceiling-oracle-dev/` | 1 GPU |
| Experiment cell | `python -m eda.cli run --arm A --seed N --backend hf` | `runs/exp/<arm>-s<N>/` | 1 GPU per cell |
| Report generation | `python -m eda.cli report --runs runs/exp --out runs/report` | `runs/report/report.{md,json}` | CPU, seconds |

Run directories under `runs/*/` are gitignored because trajectories and library
snapshots are large. Re-run any cell with the commands below.

---

## 1. Verify the harness offline

Before touching a GPU, verify that the canonical solution passes 100% of tasks
through the real prompt builder, subprocess sandbox, pipe-backed rig, grader
and ledger:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
pytest
python -m eda.cli probe --backend reference --split dev
```

The `reference` backend is not an arm — it inspects the task prompt and emits
the reference solution. If hard-tier reference success is anything below
`100.0%`, stop and fix the harness before trusting any model run.

## 2. Measure the floor (`Phase 0f`)

The falsification probe runs `no-memory` on the `dev` split (never `probe`, so
the frozen evaluation split is not burned during calibration):

```bash
python -m eda.cli probe \
  --backend hf \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --split dev \
  --max-steps 10 \
  --out runs/probe-dev-qwen7b
```

If the unaided model already solves ≥ 90% of `hard`, the environment has no
headroom and the tiers must be retuned. Conversely, if it solves 0% of every
tier above `easy`, a library that learns from its own successes cannot
bootstrap (see [Results](results.md) for how this surfaced and was resolved).

## 3. Measure the ceiling (`oracle-skills`)

Run the hand-written 4-skill library (`src/eda/library/oracle_lib.py`) on the
same `dev` split and step budget:

```bash
python -m eda.cli run \
  --arm oracle-skills \
  --seed 1 \
  --backend hf \
  --max-steps 10 \
  --checkpoints 0 \
  --stream-limit 1 \
  --probe-split dev \
  --out runs/ceiling-oracle-dev
```

Because checkpoint 0 runs before any stream task, this isolates the ceiling: how
much a known-good library is worth on this exact model and environment.

## 4. Run Phase 5 experiment cells

Each cell runs one `(arm, seed)` pair through the 50-task `stream` split in a
deterministic shuffled order (`tasks.stream_order(seed)`), pausing at each
checkpoint (default `0,10,20,30,40,50`) to freeze the library, snapshot it to
disk, and evaluate on the 30-task `probe` split:

```bash
for arm in no-memory recall skills skills-no-curation oracle-skills; do
  python -m eda.cli run \
    --arm "$arm" \
    --seed 1 \
    --backend hf \
    --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --max-steps 10 \
    --checkpoints 0,10,25,50 \
    --out "runs/exp/${arm}-s1"
done
```

Each cell writes:

- `curve.json` — updated incrementally after every checkpoint so a killed job
  is still usable.
- `stream.jsonl` — one trajectory record per stream task.
- `probe-after-NNN/trajectories.jsonl` — frozen-probe trajectories at each
  checkpoint.
- `library/` and `snapshots/probe-after-NNN/` — on-disk skills (`.py` +
  `.meta.json` + `index.json`) and checkpoint snapshots.
- `summary.json` — full run metadata, per-tier summaries, memory stats, and
  `ledger_by_tag` separating `stream` compute from `probe` compute.

On a Slurm cluster, `scripts/experiment.sbatch` launches all `(arm, seed)`
cells as a job array. See the [cluster guide](guides/cluster.md).

## 5. Build the report

```bash
python -m eda.cli report --runs runs/exp --out runs/report --checkpoint 50
```

This discovers every finished cell under `runs/exp`, aggregates curves across
orderings, computes paired bootstrap confidence intervals (10,000 resamples,
paired on probe task and ordering seed), audits negative transfer and skill
memorization, and writes `report.md` and `report.json`. Findings are derived
mechanically from the data and include explicit null-result branches.
