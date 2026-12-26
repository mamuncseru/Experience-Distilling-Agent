# Getting Started

This page takes you from a fresh clone to a verified harness in a few minutes.
Nothing here needs a GPU, a network connection or a model download.

!!! warning "Work in progress"
    The environment, runtime, all five arms, curation, analysis and the report
    generator are built and tested. The no-memory floor and the oracle ceiling
    have been measured on the `dev` split. The full Phase 5 experiment (all arms
    under several stream orderings) is not finished, and the LoRA stretch
    (Phase 7) has not started. See the [roadmap](roadmap.md).

---

## Requirements

- **Python 3.10 or later** (developed on 3.11), on Linux or macOS. The sandbox
  uses POSIX `resource` limits and `os.setsid`, so it will not run on Windows.
- `numpy` and `pytest` are all the tests, the rig, the sandbox, the library
  and the offline reference backend need.
- `torch`, `transformers` and `huggingface_hub` only for the real `hf` backend
  (Qwen2.5-Coder-7B-Instruct) and the embedding retriever
  (`all-MiniLM-L6-v2`). Without them the retriever falls back to a lexical one.

## Install

```bash
git clone https://github.com/mamuncseru/Experience-Distilling-Agent.git
cd Experience-Distilling-Agent

python -m venv .venv && source .venv/bin/activate
pip install numpy pytest            # CPU path: tests, rig, reference backend
pip install -r requirements.txt     # everything, including the hf backend
```

!!! note "Optional extras in `requirements.txt`"
    `requirements.txt` also lists `anthropic`, `peft`, `trl` and `datasets`.
    They are for an Anthropic backend and the Phase 7 LoRA stretch, neither of
    which exists in `src/` yet, so you can skip them.

There is no package to install. The tests put `src/` on the path themselves
(`tests/conftest.py`). For the CLI and your own scripts, set it once:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

---

## Step 1: Run the test suite

```bash
pytest
```

You should see **199 passed** in under half a minute. A few of the tests matter
more than the rest:

- `tests/test_tasks.py` checks, by execution, that every task is solvable by
  the reference procedure and fails for a reader that skips any rule active at
  its tier, including the compensating two-error reader.
- `tests/test_abstract.py` checks that a "skill" returning its origin task's
  answer as a constant is rejected by the variant-instrument gate.
- `tests/test_runtime.py` covers the sandbox import barrier and the ledger.
- `tests/test_experiment.py` checks the frozen-probe contract: no library
  writes, stat updates or abstraction during probing.

## Step 2: Check the harness end to end

```bash
python -m eda.cli probe --backend reference --split dev
```

The `reference` backend is not an arm. It reads the task from the prompt and
replies with the canonical solution, so it exercises the prompt builder,
sandbox, rig, grader, runner and ledger with no model at all. If it does not
score 100%, the harness is broken and no model result measured through it can
be trusted. The tail of the output:

```text
overall   n= 40  success=100.0%  steps@success=1.0  tokens/task=1193
  easy     n=  6  success=100.0%  steps@success=1.0
  units    n= 12  success=100.0%  steps@success=1.0
  medium   n= 11  success=100.0%  steps@success=1.0
  hard     n= 11  success=100.0%  steps@success=1.0

ledger: {'llm_calls': 40, 'prompt_tokens': 40642, 'completion_tokens': 7088, 'total_tokens': 47730, 'llm_wall_s': 0.201}
written to /path/to/Experience-Distilling-Agent/runs/probe-dev-reference

harness check: hard-tier reference success = 100.0% (OK)
```

Token counts from offline backends are `len(text) // 4`, not a real tokenizer.
Every reported number comes from the `hf` backend's true counts.

## Step 3: Look at the tasks

```bash
python -m eda.cli tasks --split probe | head -8
```

```text
probe-000  easy   rms_uv                     Report rms(x) in microvolts for channel 3, using the first 128 samples acquired at gain 1.
probe-001  easy   rms_uv                     Report rms(x) in microvolts for channel 1, using the first 128 samples acquired at gain 1.
probe-002  easy   peak_to_peak_uv            Report peak_to_peak(x) in microvolts for channel 1, using the first 64 samples acquired at gain 1.
probe-003  easy   peak_to_peak_uv            Report peak_to_peak(x) in microvolts for channel 1, using the first 64 samples acquired at gain 1.
probe-004  easy   peak_to_peak_uv            Report peak_to_peak(x) in microvolts for channel 3, using the first 64 samples acquired at gain 1.
probe-005  easy   rms_uv                     Report rms(x) in microvolts for channel 3, using the first 64 samples acquired at gain 1.
probe-006  units  rms_uv                     Report rms(x) in microvolts for channel 2, using the first 256 samples acquired at gain 32.
probe-007  units  peak_to_peak_uv            Report peak_to_peak(x) in microvolts for channel 2, using the first 128 samples acquired at gain 32.
```

Splits are generated from fixed seed ranges, so these are the same tasks on
every machine.

---

## The CLI at a glance

| Command | What it does |
| --- | --- |
| `python -m eda.cli tasks --split S` | List a split (`dev`, `stream`, `probe`, `heldout_combo`) |
| `python -m eda.cli probe ...` | Run the no-memory agent over one split (the Phase 0f falsification probe) |
| `python -m eda.cli run --arm A --seed N ...` | Run one (arm, ordering) cell of the experiment with frozen-probe checkpoints |
| `python -m eda.cli report --runs DIR --out DIR` | Build the Markdown + JSON report from finished runs |

## What next

- Walk through the whole pipeline in the [End-to-End Guide](end-to-end.md).
- Read [Concepts](concepts.md) for the rig, the arms and the four contracts.
- Jump straight to the [Results](results.md).
