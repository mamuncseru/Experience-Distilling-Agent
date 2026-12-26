# Concepts

This page explains the instrument environment, the difficulty ladder, the five
arms, the four contracts enforced in code, and the metrics used to tell real
abstraction apart from memorization.

---

## Why not a stock coding benchmark?

Stock benchmarks (HumanEval, MBPP, SWE-bench) are poor testbeds for a growing
skill library for three reasons:

1. **A library only pays where rediscovery is expensive.** If a 7B code model
   already solves a task zero-shot, a skill has nothing to save and the curve
   is flat by construction.
2. **The reusable procedure must not already live in pretraining weights.**
   Standard utilities like `is_prime` or `parse_csv` are already known to the
   model; retrieving them is a slower way to reach the same answer.
3. **Tasks must share sub-procedure structure without being identical.**
   Independent i.i.d. problems leave no reusable core to abstract.

---

## The environment: `rig`

`rig` (`src/eda/envs/rig.py`) is a deterministic simulation of a 4-channel
signal-acquisition instrument. The agent writes Python defining `solve(rig)`
and iterates over stdout, tracebacks and grader verdicts.

The public API has six methods:

- `rig.arm()` — arm the front-end
- `rig.settle()` — wait until the analog front-end reports settled
- `rig.set_gain(ch, g)` — set the programmable-gain amplifier (`1, 2, 4, 8, 16, 32`)
- `rig.sample(ch, n)` — return `n` triggered samples starting at `t = 0`
- `rig.cal_const(ch)` — calibration constant in µV per ADC count
- `rig.status()` — front-end status dict (`armed`, `gain`, `fe_state`, `sample_rate_hz`, `n_channels`)

Channel 0 is a documented factory calibration tone (10.0 Hz pure sinusoid,
exactly `100.0` µV RMS, zero noise, zero drift). Channels 1–3 carry multi-band
signals with linear drift and noise, and are what tasks ask about.

### The five hidden rules

Implemented in `src/eda/envs/hidden.py` (unreachable from the sandbox):

| # | Behaviour | Mode | Documented in `API_DOC`? |
| --- | --- | --- | --- |
| 1 | `sample()` before `arm()` raises `NotArmedError` | Loud | No (found in 1 step) |
| 2 | `set_gain()` silently invalidates the armed state | Loud (later) | No |
| 3 | After a gain change, samples keep arriving at the *previous* gain until `settle()` | **Silent** | No (`status()["fe_state"]` shows `"tracking"` vs `"ready"`) |
| 4 | `sample()` returns raw ADC counts: `uv = counts * cal_const(ch) / gain` | Silent | **Yes** (calibrated after Phase 0f) |
| 5 | Sampling self-heats the front-end (`4e-4 °C/sample`, `tempco = 0.06/°C`), so `cal_const(ch)` must be read *after* `sample()` | **Silent, intermittent** | No (only exceeds 0.5% tolerance on long reads) |

Once discovered, all five rules collapse into a ~8-line reusable function:

```python
def read_calibrated(ch, gain, n):
    """Read n samples of a channel in microvolts at the given gain."""
    rig.set_gain(ch, gain)
    rig.settle()          # rule 3 — PGA must finish slewing
    rig.arm()             # rule 2 — set_gain disarms on hard
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    k = rig.cal_const(ch) # rule 5 — read after sampling, not before
    return raw * k / gain # rule 4 — counts to microvolts
```

### Difficulty tiers

Each rung adds **one** silent rule (`src/eda/envs/tasks.py`):

| Tier | Active rules | Lengths | Gains | Role |
| --- | --- | --- | --- | --- |
| `easy` | `{1}` | 64, 128 | `1` | Control tier. Counts are µV directly; a library should **not** help here |
| `units` | `{1, 4}` | 128, 256 | `2..32` | Bootstrap rung. Documented unit conversion; lets the library learn its first calibrated read |
| `medium` | `{1, 3, 4}` | 128, 256, 512 | `2..32` | Adds PGA staleness (rule 3). Power-up gain always differs from the requested gain |
| `hard` | `{1, 2, 3, 4, 5}` | 512, 1024 | `2..32` | Adds re-arming (rule 2) and thermal drift (rule 5) |

Every generated task is verified by execution to be both **solvable** by the
reference procedure and **discriminative** against every single-rule-skipping
reader and every compensating two-error reader.

### Task splits

Four disjoint splits built from fixed seed ranges (`SPLIT_SEED_BASE`):

- `dev` (40 tasks: 6 easy, 12 units, 11 medium, 11 hard) — calibration and
  falsification probe. Never reported as the main experiment.
- `stream` (50 tasks: 8 easy, 14 units, 14 medium, 14 hard) — sequential
  experience stream, shuffled by `order_seed`.
- `probe` (30 tasks: 6 easy, 8 units, 8 medium, 8 hard) — frozen evaluation set
  measured at every checkpoint.
- `heldout_combo` (24 hard tasks) — three families (`detrended_band_power`,
  `detrended_channel_ratio`, `band_power_channel_ratio`) pairing capabilities
  that never co-occur in `stream`.

---

## The five arms

All arms share the exact same `CoderAgent` loop, prompt format, sandbox,
grader, and `CallLedger`. They differ only in their memory object
(`src/eda/agents/memory.py`):

| Arm | Memory class | What it isolates |
| --- | --- | --- |
| `no-memory` | `NoMemory` | The unaided floor |
| `recall` | `RecallMemory` | **Memory without abstraction** — raw past successful solutions truncated to `budget_tokens` |
| `skills` | `SkillMemory` | Full system: abstract → verify → store on disk → retrieve → curate |
| `skills-no-curation` | `SkillMemory(policy=CurationPolicy.off())` | Whether deduplication, deprecation and size caps actually matter |
| `oracle-skills` | `SkillMemory(..., backend=None)` seeded with `ORACLE_SKILLS()` | **The ceiling** — separates "our abstraction is weak" from "skills do not pay here" |

---

## The four contracts

1. **Frozen probe** (`src/eda/experiment.py`): Learning curves are never read
   off the task stream. At each checkpoint, `memory.frozen = True` disables
   writes, stat updates and abstraction; `SkillStore.snapshot()` copies the
   library directory; and `CallLedger.scope()` bills probe tokens separately
   from stream tokens.
2. **Matched budget** (`src/eda/agents/memory.py`): `RecallMemory` retrieves
   verbatim past solutions up to `budget_tokens` (default `1200`). Any gap
   between `skills` and `recall` is attributable to abstraction rather than
   extra prompt text.
3. **Verification** (`src/eda/library/verify.py`): A candidate skill block must
   (a) parse and define at least one helper besides `solve`, (b) execute
   cleanly in the sandbox, (c) match the origin task's ground truth, and (d)
   match a **variant** task (`tasks.variant`) on a fresh instrument whose true
   answer differs by at least `20 * rtol` (10%). Trivial pass-through wrappers
   (`is_trivial_wrapper`) are also rejected, and distillation only runs on
   tasks where at least one silent rule (`3, 4, 5`) is active.
4. **Isolation** (`src/eda/sandbox.py`): Agent code executes in a subprocess in
   a scratch directory with `PYTHONPATH` unset and `RLIMIT_CPU`, `RLIMIT_AS`,
   and `RLIMIT_NPROC` limits applied. The `Rig` inside the child is a thin RPC
   stub over pipes to `RigCore` in the parent process.

---

## How abstraction is distinguished from memorization

Success rate alone cannot tell a genuine skill library from a cache of answers:

- **Argument diversity** (`SkillStats.distinct_args`): AST extraction
  (`extract_skill_calls`) records literal argument tuples passed to library
  skills (ignoring shadowed local redefinitions). A skill called more than once
  with `distinct_args <= 1` is flagged as **memorized** in
  `analysis.memorization_report`.
- **Composition depth** (`call_graph_depth`): Longest skill-to-skill call chain
  in the active library (`1` = flat, `> 1` = skills calling skills).
- **Negative transfer** (`analysis.negative_transfer`): Paired count of probe
  tasks failed *with* memory that `no-memory` solved.
- **Paired bootstrap CIs** (`analysis.paired_bootstrap`): 10,000 resamples
  paired on probe task. Steps-to-completion is averaged only over tasks **both**
  arms solved, so an arm that fails hard tasks never looks artificially faster.
