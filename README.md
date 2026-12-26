# Experience-Distilling Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-ea580c)](https://mamuncseru.github.io/Experience-Distilling-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

An agent that distils its own successful solutions into **named, parameterized,
verified** Python skills stored on disk, then retrieves and composes them on
later tasks — measured on a **frozen probe set** against raw trajectory recall
at a **matched token budget** and a hand-written ceiling library.

📖 **Documentation:** <https://mamuncseru.github.io/Experience-Distilling-Agent/>

## The question

> Does *abstraction* buy anything over *raw recall* at the same token budget —
> and is a rising curve evidence of a better library, or just of an easier task
> order?

Carrying something forward helps; retrieving any relevant past text into the
context helps. Almost every published skill-library result is reported as a
rising curve over a sequential task stream, which confounds library growth with
task order, context length and memorization. This project builds a custom
signal-acquisition instrument (`rig`) with hidden, silent failure modes where
rediscovery is expensive, and enforces four contracts in code so the comparison
stays falsifiable.

## Headline result

### 1. The ceiling holds decisively (`dev` split, 40 tasks)

With `Qwen2.5-Coder-7B-Instruct` at a 10-attempt budget before rule 4 was
documented in the manual, the unaided floor solved 0% of `units`, `medium` and
`hard` tasks, while a hand-written 4-skill `oracle-skills` library lifted
overall success by **+72.5 percentage points** and cut tokens per task by
**6×**:

| Tier | `no-memory` | `oracle-skills` | Δ |
| --- | --- | --- | --- |
| `easy` (control) | 83.3% | 66.7% | **−16.7%** |
| `units` | 0.0% | **100.0%** | +100.0% |
| `medium` | 0.0% | **90.9%** | +90.9% |
| `hard` | 0.0% | **72.7%** | +72.7% |
| **overall** | **12.5%** | **85.0%** | **+72.5%** |

Tokens per task fell from **28,207** to **4,709**. Even a perfect library
caused negative transfer on the `easy` control tier (−16.7 pts).

### 2. Preliminary Phase 5 curve (`probe` split, 30 tasks, `seed=1`)

After documenting the counts-to-microvolts conversion (rule 4) so the library
can bootstrap on `units` while leaving settling (rule 3) and thermal drift
(rule 5) undocumented, a first full 50-task ordering (`seed=1`) across all five
arms on the frozen `probe` set gives:

| Arm | After 0 | After 10 | After 25 | After 50 | `medium` (50) | `hard` (50) |
| --- | --- | --- | --- | --- | --- | --- |
| `no-memory` | 46.7% | 46.7% | 46.7% | 46.7% | 0.0% | 0.0% |
| `recall` | 46.7% | 50.0% | 46.7% | 53.3% | 25.0% | 0.0% |
| `skills` | 46.7% | 46.7% | 40.0% | **80.0%** | **62.5%** | **62.5%** |
| `skills-no-curation` | 46.7% | 46.7% | 40.0% | 36.7% | 0.0% | 0.0% |
| `oracle-skills` | 86.7% | 86.7% | 86.7% | 86.7% | 87.5% | 75.0% |

On this single ordering, `skills` beats `no-memory` by **+33.3 pts** and
`recall` by **+26.7 pts** (both paired bootstrap CIs excluding zero) while
cutting probe tokens by 9,150/task vs `no-memory`, and `skills-no-curation`
drops 10 points below the floor. Multi-ordering runs (`seeds 2–5`) are still
pending, so treat this as preliminary. See
[Results](https://mamuncseru.github.io/Experience-Distilling-Agent/results/)
for every table.

## Quick start

```bash
git clone https://github.com/mamuncseru/Experience-Distilling-Agent.git
cd Experience-Distilling-Agent
pip install numpy pytest                     # CPU path (tests + reference backend)
# pip install -r requirements.txt            # adds torch/transformers for hf backend

pytest                                       # 199 tests, CPU only
export PYTHONPATH="$PWD/src:$PYTHONPATH"
python -m eda.cli probe --backend reference --split dev   # harness check: 100%
python -m eda.cli tasks --split probe | head -8
```

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **Frozen probe:** the headline curve is measured on the same held-out probe set at every checkpoint with the library read-only and snapshotted | `experiment.evaluate_frozen`, `memory.frozen`, `SkillStore.snapshot`, scoped `CallLedger` |
| **Matched budget:** `recall` retrieves raw past solutions truncated to the token budget; any gap to `skills` is attributable to abstraction | `RecallMemory(budget_tokens=...)` |
| **Verification:** a candidate skill must parse, run in the sandbox, pass its origin task, and pass a *variant* instrument with a different answer | `library.verify.verify` + `tasks.variant` |
| **Isolation:** agent code runs in a subprocess with `PYTHONPATH` cleared; `RigCore`, hidden rules and truth live in the parent process behind a pipe | `sandbox.run_code` |

## Status

| Phase | State |
| --- | --- |
| 0: Scaffold, `rig` simulation, task generator, exact graders | ✅ Done |
| 0f: Falsification probe (`no-memory` floor & `oracle-skills` ceiling on `dev`) | ✅ Done (calibration settled) |
| 1–4: Sandbox runtime, baselines, skill library, AST curation | ✅ Done |
| 5: Multi-ordering experiment (50 tasks × orderings × 5 arms) | 🚧 Runner done; `seed=1` finished, additional orderings pending |
| 6 & 8: Analysis (paired bootstrap CIs, memorization audit) & report generator | ✅ Built and tested; awaiting full multi-ordering data |
| 7: LoRA distillation stretch (weights vs retrieval vs both) | ⏳ Not started |

The full plan, design rationale and defect log are in [ROADMAP.md](ROADMAP.md).

## Layout

```
src/eda/
  envs/         rig.py (public API), hidden.py (state machine), signal_model.py,
                tasks.py (generator & splits), graders.py, reference.py
  backends/     base.py, mock.py, oracle.py (reference), hf.py (Qwen2.5-Coder)
  library/      skill.py, store.py, abstract.py, verify.py, retrieve.py,
                curate.py, oracle_lib.py
  agents/       coder.py (task loop), memory.py (NoMemory / RecallMemory / SkillMemory)
  sandbox.py    Subprocess executor with pipe-backed RPC and import barrier
  ledger.py     CallLedger — single source of truth for LLM calls and tokens
  runner.py     Task execution, JSONL trajectory logging, summaries
  experiment.py Frozen-probe runner, checkpointing, library snapshots
  analysis.py   Curves, paired bootstrap CIs, negative transfer, memorization audit
  report.py     Derived Markdown + JSON report (with null-result branches)
  cli.py        tasks | probe | run | report
scripts/        Slurm wrappers for probe, ceiling and Phase 5 array runs
tests/          199 offline unit and contract tests
docs/           This project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
