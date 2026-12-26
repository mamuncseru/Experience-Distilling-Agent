# Results

All numbers below come from real `Qwen2.5-Coder-7B-Instruct` runs on the
project's `rig` benchmark. The `dev`-split floor and ceiling measurements are
complete; the multi-ordering Phase 5 experiment is still in progress, with the
first ordering (`seed=1`) finished across all five arms.

!!! warning "Preliminary Phase 5 data"
    Only one stream ordering (`seed=1`) has completed all five arms so far.
    The Phase 5 protocol requires multiple shuffled orderings before calling
    the headline result final. Treat the `probe` tables below as preliminary.

---

## 1. Floor vs. ceiling (`dev` split, 40 tasks)

Before documenting rule 4 (the counts-to-microvolts conversion) in `API_DOC`,
both `no-memory` and `oracle-skills` were run on the 40-task `dev` split with
a 10-attempt budget (`max_steps=10`).

| Tier | `n` | `no-memory` | `oracle-skills` | Δ |
| --- | --- | --- | --- | --- |
| `easy` | 6 | 83.3% | 66.7% | **−16.7%** |
| `units` | 12 | 0.0% | **100.0%** | +100.0% |
| `medium` | 11 | 0.0% | **90.9%** | +90.9% |
| `hard` | 11 | 0.0% | **72.7%** | +72.7% |
| **overall** | **40** | **12.5%** | **85.0%** | **+72.5%** |

| Metric | `no-memory` | `oracle-skills` | Ratio |
| --- | --- | --- | --- |
| Mean tokens / task | 28,207 | **4,709** | **6.0× fewer** |
| Mean LLM calls / task | 8.88 | **2.58** | 3.4× fewer |

Three takeaways from the ceiling check:

1. **Skills pay decisively here.** Providing the four atomic procedures lifts
   success by +72.5 points while cutting token cost by 6×.
2. **Even a perfect library causes negative transfer.** On the `easy` control
   tier, `oracle-skills` dropped from 83.3% to 66.7% (1.75 steps on successes
   vs. 1.0 for `no-memory`).
3. **Cold start blocked learning.** With rule 4 undocumented, the unaided model
   printed the right calibration-tone diagnostic (`250.05 uV` vs `100.0 uV`
   expected) and still failed to divide by `gain/cal`. With 0% success on every
   tier above `easy`, a learned library could never start.

### After documenting rule 4 (`dev` split, `no-memory`)

Adding the counts-to-microvolts formula to `API_DOC` (leaving rules 3 and 5
undocumented) moved the `dev` floor to the intended bootstrap regime:

| Tier | `n` | Success | Steps (solved) | Tokens / task |
| --- | --- | --- | --- | --- |
| `easy` | 6 | 100.0% | 1.0 | 1,078 |
| `units` | 12 | 100.0% | 1.0 | 1,163 |
| `medium` | 11 | 0.0% | — | 40,536 |
| `hard` | 11 | 0.0% | — | 27,855 |
| **overall** | **40** | **45.0%** | **1.0** | **19,318** |

---

## 2. Preliminary Phase 5 results (`probe` split, 30 tasks, `seed=1`)

All five arms run over the 50-task `stream` split (`order_seed=1`,
`max_steps=10`), evaluated on the frozen 30-task `probe` split at checkpoints
0, 10, 25 and 50.

### Learning curves (frozen probe set)

| Arm | 0 | 10 | 25 | 50 | Skills |
| --- | --- | --- | --- | --- | --- |
| `no-memory` | 46.7% | 46.7% | 46.7% | 46.7% | 0 → 0 |
| `recall` | 46.7% | 50.0% | 46.7% | 53.3% | 0 → 0 |
| `skills` | 46.7% | 46.7% | 40.0% | **80.0%** | 0 → 7 |
| `skills-no-curation` | 46.7% | 46.7% | 40.0% | 36.7% | 0 → 7 |
| `oracle-skills` | 86.7% | 86.7% | 86.7% | 86.7% | 4 → 4 |

### Success by tier at checkpoint 50

| Arm | `easy` (6) | `units` (8) | `medium` (8) | `hard` (8) |
| --- | --- | --- | --- | --- |
| `no-memory` | 100.0% | 100.0% | 0.0% | 0.0% |
| `recall` | 100.0% | 100.0% | 25.0% | 0.0% |
| `skills` | 100.0% | 100.0% | **62.5%** | **62.5%** |
| `skills-no-curation` | 100.0% | 62.5% | 0.0% | 0.0% |
| `oracle-skills` | 100.0% | 87.5% | 87.5% | 75.0% |

### Paired comparisons at checkpoint 50

Paired bootstrap CIs (10,000 resamples over the 30 shared probe tasks; `*`
means the 95% CI excludes zero). Steps are averaged only over tasks **both**
arms solved.

| Comparison | Success rate Δ | Steps Δ (both solved) | Tokens Δ | Seeds sig. |
| --- | --- | --- | --- | --- |
| `skills` vs `no-memory` | **+0.333** [+0.167, +0.500] `*` | +0.000 [+0.000, +0.000] | **−9,150** [−15,770, −2,590] `*` | 1/1 |
| `skills` vs `recall` | **+0.267** [+0.067, +0.467] `*` | +0.000 [+0.000, +0.000] | **−12,173** [−20,276, −3,361] `*` | 1/1 |
| `recall` vs `no-memory` | +0.067 [+0.000, +0.167] | +0.000 [+0.000, +0.000] | +3,023 [−590, +6,376] | 0/1 |
| `oracle-skills` vs `no-memory` | **+0.400** [+0.200, +0.600] `*` | +0.231 [+0.000, +0.462] | **−12,915** [−19,371, −6,353] `*` | 1/1 |

### Negative transfer & memorization audit (`seed=1`)

- **Negative transfer** (probe tasks failed with memory that `no-memory` passed):
  - `skills` vs `no-memory`: **0 hurt**, 10 helped
  - `recall` vs `no-memory`: **0 hurt**, 2 helped
  - `oracle-skills` vs `no-memory`: **1 hurt**, 13 helped
- **Memorization audit (`skills`, `seed=1`)**: 7 active skills, 5 ever called,
  2 flagged as memorized (called > 1 time with `distinct_args <= 1`), mean
  distinct argument tuples **2.6**, composition depth **1**.
- **Curation mattered sharply on `seed=1`**: `skills` and `skills-no-curation`
  tracked identically through checkpoint 25 (40.0%, 3 skills), then diverged by
  43.3 points at checkpoint 50 (`80.0%` vs `36.7%`, with `skills-no-curation`
  losing `units` tasks it previously passed).

---

## Known limitations

- **Single ordering so far.** `seed=1` is encouraging, not decisive. The
  protocol requires multiple shuffled orderings to rule out a lucky task order.
- **The calibration tone is a design compromise.** Returning pass/fail with no
  numeric error prevents rescaling hacks, so channel 0 provides a 100.0 µV RMS
  self-check. That makes rules 3 and 4 easier to probe, though rule 5 remains
  length-dependent and invisible to short tone checks.
- **Research sandbox, not a security boundary.** It isolates honest mistakes
  and blocks importing `eda.*`, not deliberately adversarial code.
- **Mock/reference token counts are `len(text) // 4`.** Only `hf` runs report
  true tokenizer counts.
