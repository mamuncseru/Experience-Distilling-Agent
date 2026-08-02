# Roadmap — Experience-Distilling Agent

Living plan. Updated as phases land.

**Goal.** Give an agent a *skill library that grows from its own successes*. As it
solves tasks, it abstracts what worked into **named, parameterized, verified**
skills written to disk, then retrieves and composes them on later tasks. Measure
whether **success rate rises** and **steps-to-completion falls** as the library
grows across 50 sequential tasks.

The question is not "does carrying something forward help." Of course it does —
retrieving *any* relevant past text into the context helps. The interesting
question is narrower and much easier to get wrong:

> **Does *abstraction* buy anything over *raw recall* at the same token budget —
> and is the curve evidence of a better library, or just of an easier task
> order?**

Almost every published skill-library result is reported as a rising curve over a
sequential task stream. That curve is not, on its own, evidence of learning. It
confounds at least four things, and this project's design is mostly about
separating them.

## Decisions locked in

| Decision | Choice | Why |
| --- | --- | --- |
| Compute | Slurm `gpu` partition, `nedc_012` — 4× A40 48GB, idle, no walltime limit | Same cluster as the sibling world-model and TTC projects |
| Backend | Mock-first (deterministic, offline) with a real `hf` backend behind one interface; `anthropic` stubbed for when a key exists | No API key on this host, and tests/CI must run with no GPU and no network |
| Policy model | `Qwen2.5-Coder-7B-Instruct` — already in the local HF cache | Skills are code; a code model is the honest choice. 0.5B/1.5B cached as cheap ablation rungs |
| Retrieval | `all-MiniLM-L6-v2` embeddings over skill descriptions — already cached | Standard, cheap, and offline. A lexical BM25 retriever is the ablation floor |
| Skill form | Python function + docstring + captured unit tests, one file per skill | Makes "parameterized" native to a signature, verification exact, and composition mechanically measurable via the AST call-graph |
| Environment | **Custom instrument rig** (`rig`), not a stock coding benchmark | Headroom has to be *built in*. See "Why not a stock benchmark" below |
| Accounting | Every LLM call and token charged to one shared `CallLedger` | An agent that self-reports its own cost can flatter itself |
| Determinism | Rig fully deterministic; seeds fixed per task | Otherwise "the skill was wrong" is indistinguishable from "the rig rolled differently" |

## The four contracts

A skill-library result is only as honest as its isolation, its accounting, and
its measurement protocol. All four are enforced in code, not by convention.

### 1. The frozen-probe contract — the headline curve is never the task stream

Improvement is **never** read off the sequential stream of 50 tasks. It is
measured on a **fixed probe set**, held out and identical at every checkpoint
(after tasks 0, 10, 20, 30, 40, 50), with the library **frozen** and **no
writes** permitted during probing.

This is the single most important decision in the project. Reading the curve off
the stream itself confounds library growth with task order: if tasks 40–50
happen to be easier, or happen to resemble each other, the curve rises for
reasons that have nothing to do with learning. The same probe set at every
checkpoint makes the x-axis "how much experience" and holds everything else
still.

The stream is additionally run under **N=5 shuffled orderings** with different
seeds, and the headline number is the mean across orderings with a paired
bootstrap CI. A result that survives only one ordering is not a result.

### 2. The matched-budget contract — abstraction must beat recall at equal tokens

The `skills` agent gets retrieved skill source in its context. If the baseline
gets nothing, the comparison partly measures "more relevant text in the prompt,"
which is not the claim.

So the primary control is **`recall`**: the same agent, retrieving **raw past
successful trajectories** instead of abstracted skills, truncated to the *same
measured token budget* the skill agent actually spent. Any gap between `skills`
and `recall` is attributable to abstraction. Any gap between `recall` and
`no-memory` is attributable to memory alone.

If `skills` cannot beat `recall` at matched tokens, then the abstraction step is
decoration, and that is the result.

### 3. The verification contract — nothing enters the library unverified

A candidate skill is admitted only if it (a) parses, (b) imports cleanly in a
sandbox, (c) passes the unit tests captured from the task instance that produced
it, and (d) still passes them when re-run against a *fresh* rig seed. Condition
(d) is what separates a skill from a memorized constant.

Skills are stored to disk as real files and imported as real modules. There is
no in-memory shortcut, because the disk round-trip is where a lot of plausible
designs quietly break.

### 4. The isolation contract — the agent may not read the rig's hidden rules

The rig's hidden state machine and the task graders live in modules the sandbox
cannot import. The agent sees only: the terse public API docstrings, whatever
its own code prints, and pass/fail plus a diagnostic line from the grader. An
agent that can read the answer key is not learning from experience.

## Why not a stock benchmark

HumanEval, MBPP, SWE-bench and friends were considered and rejected for v1:

- **A library can only pay where rediscovery is expensive.** If a 7B code model
  already solves a task zero-shot, there is nothing for a skill to save, and the
  curve is flat by construction. Stock Python benchmarks are largely in that
  regime — which is the `easy`-tier problem: an experiment that cannot fail.
- **The reusable structure must be genuinely unknown to the model.** If the
  subroutines are `is_prime` or `parse_csv`, the model already has them from
  pretraining and the library is a slower way to reach the same answer. The
  procedures that matter have to *contradict or exceed the model's prior*.
- **Tasks must share sub-procedure structure without being identical.** Stock
  benchmarks are deliberately i.i.d. and independent, which is exactly the
  regime where no library can help. Reuse has to be possible but not trivial.

## The environment: `rig`

A deterministic simulation of a multi-channel signal-acquisition instrument,
driven through a small Python API. The agent writes code, runs it in a sandbox,
sees stdout and tracebacks, and iterates.

The public API is documented the way real instrument APIs actually are: terse,
accurate as far as it goes, and **silent about the rules that bite**. Five
hidden behaviours do the work:

| # | Hidden rule | Failure mode | Why it is here |
| --- | --- | --- | --- |
| 1 | `sample()` before `arm()` raises | Loud | A gentle on-ramp; found in one step |
| 2 | `set_gain()` silently invalidates the armed state | Loud, but only later | Punishes copy-paste ordering |
| 3 | After a gain change, samples are **stale** until `settle()` — and stale data is plausible, not obviously broken | **Silent** | The load-bearing rule. Cannot be guessed, cannot be seen in the output, only inferred from a wrong final answer |
| 4 | `sample()` returns raw ADC counts; physical units need `counts * cal_const(ch) / gain` | Silent | Forces a multi-call procedure, which is what makes a skill worth storing |
| 5 | `cal_const` drifts as the rig self-heats under sustained sampling, so it must be re-fetched | Silent, intermittent | Rewards the *robust* version of a skill over the version that happened to pass once |

Rules 3–5 are the reason this environment has headroom: they are invisible in
any single successful run and must be paid for in failed attempts. Once paid
for, they collapse into a ~12-line function:

```python
def read_calibrated(ch, gain, n):
    """Read n samples from ch in microvolts at the given gain."""
    rig.set_gain(ch, gain)
    rig.settle()          # rule 3 — without this the data is silently stale
    rig.arm()             # rule 2 — set_gain invalidated the arm
    raw = rig.sample(ch, n)
    k = rig.cal_const(ch) # rule 5 — after sampling, not before
    return [c * k / gain for c in raw]   # rule 4
```

That function encodes four discovered rules. Storing it once and reusing it with
**new arguments** is precisely the effect this project is trying to measure.

### Difficulty tiers

Tiers exist so the benchmark can show where a library *doesn't* pay, which is as
much a result as where it does.

Each rung adds **exactly one** silent rule. That is not cosmetic: with `easy →
medium` activating rules 4 and 3 together, the measured no-memory floor was 0%
on both medium and hard, which is unusable (see "The cold-start problem").

| Tier | Rules active | New silent rule | Lengths | Expectation |
| --- | --- | --- | --- | --- |
| `easy` | 1, 2 | — (counts *are* µV) | 64–128 | Library should **not** help. A win here measures something other than rule discovery |
| `units` | 1, 2, **4** | counts → µV | 128–256 | The bootstrap rung. Discoverable from the calibration tone alone, so the library has something correct to learn early |
| `medium` | 1, 2, **3**, 4 | PGA staleness | 128–512 | The `units` read procedure is one `settle()` short — adapt-and-compose rather than rediscover |
| `hard` | 1, 2, 3, 4, **5** | thermal drift | 512–1024 | Library should help most; `no-memory` keeps re-paying full discovery cost |

Verified by execution across all 144 tasks — each rule is fatal exactly where
it is active, and free everywhere below:

| Reader | easy | units | medium | hard |
| --- | --- | --- | --- | --- |
| correct | 100% | 100% | 100% | 100% |
| skips rule 4 | 100% | **0%** | 0% | 0% |
| skips rule 3 | 100% | 100% | **0%** | 0% |
| skips rule 5 | 100% | 100% | 100% | **0%** |

## The arms

| Arm | What it does | What it isolates |
| --- | --- | --- |
| `no-memory` | Fresh agent every task. Nothing carried forward | The floor |
| `recall` | Retrieves raw past successful trajectories, truncated to the skill agent's measured token budget | **Memory without abstraction** — the primary control |
| `skills` | The full system: abstract → verify → store → retrieve → compose | The headline |
| `skills-no-curation` | Admits every candidate, never deprecates or dedupes | Whether curation matters, or the library survives its own bloat |
| `oracle-skills` | A hand-written ideal library, available from task 0 | **The ceiling.** Separates "our library learning is weak" from "libraries don't help here" — two failures that look identical in a flat curve |

`oracle-skills` is excluded from headline numbers; it exists to make a null
result interpretable.

## What gets measured

Success rate and steps are the headline, but neither can distinguish a growing
library from a memorizing one. The full set:

| Metric | Why it is here |
| --- | --- |
| **Success rate** (on frozen probes) | The headline. Graded by exact assertion, not an LLM judge |
| **Steps-to-completion** | The headline. Agent turns (write → execute → observe) on successes only, always reported with the success rate attached |
| **LLM calls / tokens per task** | What the win costs. Without it no comparison is honest |
| **Skill reuse rate** | Fraction of solutions that call a stored skill. Near zero means the library is write-only — a common and rarely-reported failure |
| **Argument diversity per skill** | Distinct argument tuples a skill is invoked with. **The memorization test**: a skill only ever called with the arguments it was learned from is a cached answer, not an abstraction |
| **Composition depth** | AST call-graph depth among stored skills. Measures whether skills build on skills or stay flat |
| **Held-out combination success** | Tasks needing skill pairs never co-occurring in training. The real generalization test |
| **Library size vs. utility** | Skills stored, retrieved, and *actually called*. Detects bloat |
| **Negative transfer rate** | Tasks failed *with* retrieval that the same model passes *without*. The cost nobody reports |
| **Retrieval precision@k** | Was the right skill even retrieved? Separates a retrieval failure from a reasoning failure |

## Evaluation protocol

Tasks are procedurally generated from seeds and split four ways with no overlap.
Seed ranges are fixed in code so the split cannot drift.

- **stream** — the 50 sequential tasks the library is built from, under 5 orderings.
- **probe** — frozen, identical at every checkpoint. The headline curve.
- **heldout-combo** — skill combinations never co-occurring in `stream`. Read once.
- **dev** — prompt and format development. Never reported.

## Phases

- [x] **Phase 0 — Scaffold, rig & task suite.** Repo, this roadmap, the `rig`
      simulation, the task generator, exact graders. **Done**, with three
      near-misses caught and fixed; see "What Phase 0 changed" below.
- [ ] **Phase 0f — Falsification probe.** The measurement that can kill the
      project: `no-memory` Qwen2.5-Coder-7B on the `dev` split. If it already
      solves the hard tier there is no headroom and the tiers get retuned before
      anything else is built. Run on `dev`, not `probe`, so the frozen split's
      first read is not burned before the experiment starts. *In progress.*
- [x] **Phase 1 — Core runtime.** Sandboxed executor, `LLMBackend`
      (`mock` / `hf` / `anthropic`), `CallLedger`, the task loop, and JSONL
      trajectory logging with full code/stdout/verdict records. **Done.**
- [x] **Phase 2 — Baselines.** `no-memory` as the floor and `recall` as the
      matched-budget control. Built *before* the library so the comparison
      cannot be retrofitted. **Done.**
- [x] **Phase 3 — The library.** Abstraction (trajectory → named parameterized
      function), verification, on-disk schema, embedding retrieval, and
      composition. Plus `oracle-skills` for the ceiling. **Done.**
- [x] **Phase 4 — Curation.** Dedup by alpha-renamed AST, deprecation on
      repeated failure, per-skill utility statistics, bounded growth, and the
      `skills-no-curation` ablation. **Done.**
- [ ] **Phase 5 — The experiment.** 50 sequential tasks × orderings × all arms,
      with frozen probes at every checkpoint. *Runner and frozen-probe contract
      done; blocked on the cold-start question below.*
- [x] **Phase 6 — Analysis.** Paired bootstrap CIs, per-tier breakdown,
      memorization audit, retrieval-vs-reasoning attribution, negative-transfer
      report. **Done** (awaiting data).
- [ ] **Phase 7 — LoRA distillation (stretch).** Distill successful
      trajectories into a LoRA adapter and compare *weights* against *retrieval*
      at matched task exposure. The honest framing: same experience, two
      storage media. Includes the comparison everyone skips — adapter **plus**
      library, to see whether they are additive or redundant.
- [ ] **Phase 8 — Report.** Markdown + self-contained HTML + JSON, with findings
      *derived from* the numbers.

## What Phase 0 changed

Three defects were found while building the suite. Each would have inflated the
headline number, and none was visible by inspection — all three were caught by
*executing* deliberately wrong agents against the tasks and checking they
failed.

1. **Scale-invariant families.** `dominant_freq`, and a ratio of two bands on
   the *same* channel, cancel the calibration constant and the gain. An agent
   that never discovers rules 3–5 passes them anyway. They look like hard tasks
   and grade like free ones. Both dropped.
2. **Gain 1 is the power-up state**, so `set_gain(ch, 1)` never slews the PGA
   and rule 3 silently does not fire. Medium and hard now exclude gain 1.
3. **Thermal error cancels in a quotient.** With both channels read at the same
   length, rule 5's error is identical in numerator and denominator. Measured:
   **39% of hard tasks passed with rule 5 wrong.** Ratio families now draw
   independent lengths per channel.

Generation now enforces two properties per task by execution rather than by
argument: **solvable** (the canonical procedure passes) and **discriminative**
(an agent skipping any rule active at that tier fails). Across all 124 tasks:

| Reader | easy | medium | hard |
| --- | --- | --- | --- |
| correct | 100% | 100% | 100% |
| skips rule 3 (no `settle`) | 100% | 0% | 0% |
| skips rule 4 (counts as µV) | 100% | 0% | 0% |
| skips rule 5 (early `cal_const`) | 100% | 100% | 0% |

The `easy` row is the control, not a defect: that tier disables rules 3–5, so a
large library gain there would be measuring something other than rule discovery.
The rule-5 row is 100% at medium because rule 5 is inactive at that tier.

## The cold-start problem

The Phase 0f probe confirmed headroom — and then raised the opposite risk. The
first measured floor was **easy 100%, medium 0%, hard 0%**.

Headroom that total is not a good result, it is a different failure. A library
that learns from its own successes cannot bootstrap from a 0% success rate. If
the agent only ever solves `easy` tasks, it only ever abstracts skills that
ignore rules 3–5 — and those skills are *actively wrong* on medium and hard, so
the expected curve is flat or negative and the experiment measures nothing about
skill libraries.

Reading the trajectories rather than the summary found two harness defects that
were being scored as model failure. Both are now fixed:

1. **A self-check that raises destroys the feedback channel.** The model,
   unprompted, did exactly the right thing — validated its procedure against the
   channel 0 calibration tone — and then `raise`d when the check failed. That
   grades as "no value produced", so it learned nothing about its answer, and it
   repeated the same code for four more attempts. It was one `print` from the
   answer: the tone RMS would have read ~2857 against an expected 100.0, and
   that ratio *is* gain/cal. The contract now requires `solve` to return a float
   always and to print diagnostics rather than raise.
2. **Greedy retries are a fixed point.** At temperature 0 the context grows by
   one observation and the model regenerates essentially the same code. The
   `seed` argument could not help — it does nothing when `do_sample=False`. The
   first attempt stays greedy; retries are sampled.

Neither change makes the environment easier. The first stops the agent
destroying its own evidence; the second stops the budget being spent
re-deriving an identical answer.

Three further changes followed, each forced by a measurement and each
documented at its definition site:

3. **The `units` tier**, adding rule 4 alone, so the ladder introduces one
   silent rule per rung instead of two at once.
4. **Rule 2 confined to `hard`.** It was nominally active everywhere but never
   *fired* below `units` (easy tasks are gain-1 and never call `set_gain`), so
   `units` got rules 2 and 4 simultaneously — the exact failure it existed to
   prevent. Measured: units 0/12, with the model disarmed by rule 2 and never
   reaching the units question.
5. **A step budget of 10 rather than 6.** The floor needed ~5 attempts just to
   run the calibration-tone diagnostic. A budget below the discovery cost puts
   the floor at 0 and leaves nothing for a library to improve on. All arms share
   the budget, so it does not tilt the comparison.

### The measured floor

None of it moved the floor. `no-memory` Qwen2.5-Coder-7B on `dev`, clean
benchmark, 10 attempts:

| tier | success |
| --- | --- |
| `easy` | 83.3% |
| `units` | **0%** |
| `medium` | **0%** |
| `hard` | **0%** |

The agent reaches the correct diagnostic and does not act on it. From a live
trajectory at step 5 of 6:

```
Calibration tone RMS (expected): 100.0 uV
Calibration tone RMS (measured): 250.04865151605998 uV
Warning: Calibration tone RMS mismatch
```

2.5 is exactly gain/cal. The information needed to solve the task is on screen,
printed by the agent's own code, and it proceeds with the wrong computation
anyway. This is a reasoning failure, not a harness or budget failure, and it did
not improve when the budget was raised from 6 attempts to 10.

**Conclusion: Qwen2.5-Coder-7B cannot bootstrap a skill library in this
environment.** The `oracle-skills` ceiling arm is what makes that
interpretable.

### The ceiling: the premise holds, decisively

Same `dev` tasks, same 10-attempt budget, the only difference being a
hand-written correct library available from task 0:

| tier | `no-memory` | `oracle-skills` | Δ |
| --- | --- | --- | --- |
| `easy` | 83.3% | 66.7% | **−16.7%** |
| `units` | 0.0% | **100.0%** | +100.0% |
| `medium` | 0.0% | **90.9%** | +90.9% |
| `hard` | 0.0% | **72.7%** | +72.7% |
| **overall** | **12.5%** | **85.0%** | **+72.5%** |

Tokens per task fell from 28,207 to 4,709 — a **6× cost reduction** alongside
the accuracy gain, which is the steps-to-completion claim in its strongest form.

Three things follow:

1. **Skills pay enormously here.** The environment is sound and discriminative,
   and the shortfall in the learned arm is attributable to the abstraction and
   bootstrap step, not to the premise. This is exactly the distinction the
   ceiling arm exists to make, and it is invisible in a flat learned curve.
2. **A perfect library still causes negative transfer.** `easy` drops 16.7
   points and takes 1.75 steps instead of 1.0. Retrieval hurts tasks below the
   library's complexity even when every skill in it is correct — which is what
   the `easy` control was built to detect.
3. **Rule 5 still bites with correct skills in hand.** `hard` tops out at 72.7%.

### Making rule 4 documented

Given the ceiling, the bottleneck was one specific thing: the agent could not
solve a single `units` task unaided, so the library could never start. Rather
than change the rig a fourth time, the **manual** changed: `API_DOC` now states
the counts→microvolts conversion. The hardware is untouched, rule 4 is still
fatal to get wrong, and rules 3 and 5 remain undocumented — those are behaviours
a real manual genuinely would not mention, and they are what this project
measures.

The criterion was fixed before the change, so this is calibration rather than
tuning to taste: **the floor must be non-zero on at least one tier above `easy`,
with the ceiling still well clear of it.**

## The medium tier was free, and the numbers said otherwise

Worth recording separately, because it is the most dangerous class of bug this
project can have: one that *raises the reported score*.

A live trajectory passed a medium task with two errors that cancelled exactly:

```python
rig.arm(); rig.settle()
rig.set_gain(3, 32)                   # unsettled: data still at the power-up gain
x = rig.sample(3, 128)
x_uv = [c * cal_const for c in x]     # never divides by gain
```

Skipping rule 3 meant the data arrived at the power-up gain of 1; skipping the
`/gain` of rule 4 then made `counts * cal / 1` the right answer. The agent had
understood neither rule and scored a pass. Measured across the suite, that
doubly-wrong reader passed **100% of medium tasks** — the tier tested nothing,
and two rounds of reported medium success (9.1%, then 18.2%) were entirely this
artefact.

The generator's discriminativeness filter tested each rule-skipping reader
*individually*. That is not enough: a task can be discriminative against every
single-rule error and still be free to an agent making two that cancel. The rig
now powers up at an arbitrary per-channel gain chosen to differ from the one the
task requests, and `COMPENSATING_READERS` is checked by the generator and
asserted over every split.

## Known limitations

*(Written from results, not hopes. Populated as phases land.)*

- **The calibration tone is a design compromise.** The grader returns pass/fail
  with no numeric error, because any error magnitude lets an agent rescale its
  answer until it lands inside tolerance — passing without fixing the bug, which
  is precisely the behaviour the experiment exists to detect. The cost is that
  rules 3–5 would be nearly undebuggable, so channel 0 carries a documented
  100.0 µV RMS tone as a legitimate self-check. This makes the environment
  meaningfully easier for an agent that thinks to use it. It does not trivialise
  it: rule 5 is length-dependent, so validating against the tone at n=64 gives a
  clean pass and still fails a task at n=1024.
- **The sandbox is a research boundary, not a security one.** It blocks import
  of this project's modules and caps CPU, memory and wall time, which is enough
  to stop an honest mistake or a runaway loop from wedging a 50-task run. It is
  not hardened against deliberately hostile code.
- **Token counts from the mock backend are `len/4`, not a real tokenizer.** Fine
  for testing the matched-budget plumbing; every reported number comes from the
  `hf` backend's true token counts.

## Layout

```
src/eda/
  envs/         rig.py (public API), hidden.py (state machine — sandbox cannot import),
                tasks.py (generator), graders.py (exact assertions)
  backends/     base.py, mock.py, hf.py, anthropic_backend.py
  library/      skill.py (schema), store.py (disk I/O), abstract.py (trajectory → skill),
                verify.py (admission tests), retrieve.py (embeddings), curate.py
  agents/       base.py, no_memory.py, recall.py, skills.py
  sandbox.py    Subprocess executor with import allow-list and timeouts
  ledger.py     CallLedger — the single source of truth for compute spent
  runner.py     Task loop, checkpointing, frozen-probe evaluation, resume
  analysis.py   Curves, bootstrap CIs, memorization audit
  report.py     Markdown + HTML + JSON
  cli.py        probe | play | run | sweep | report
```
