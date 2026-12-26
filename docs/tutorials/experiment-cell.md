# 04 · Run an experiment cell offline

You can exercise the entire Phase 5 runner, frozen-probe checkpointing, ledger
splitting, and Phase 8 report generator on a laptop CPU using `--backend
reference` and `--retriever lexical`.

---

## 1. Run two small cells into a temporary directory

```bash
OUT=/tmp/eda-tutorial
rm -rf "$OUT"

python -m eda.cli run \
  --arm no-memory --seed 1 --backend reference --retriever lexical \
  --stream-limit 6 --probe-limit 8 --checkpoints 0,6 \
  --out "$OUT/no-memory-s1"

python -m eda.cli run \
  --arm oracle-skills --seed 1 --backend reference --retriever lexical \
  --stream-limit 6 --probe-limit 8 --checkpoints 0,6 \
  --out "$OUT/oracle-skills-s1"
```

Output for `no-memory`:

```text
arm=no-memory order_seed=1 backend=reference max_steps=6 -> /tmp/eda-tutorial/no-memory-s1

  [checkpoint   0] probe success=100.0%  steps@success=1.0  library=0
[  1/6] stream-015 units  band_power                 PASS steps=1
[  2/6] stream-025 medium detrended_rms              PASS steps=1
[  3/6] stream-037 hard   peak_to_peak_uv            PASS steps=1
[  4/6] stream-023 medium peak_to_peak_uv            PASS steps=1
[  5/6] stream-030 medium channel_rms_ratio          PASS steps=1
[  6/6] stream-006 easy   peak_to_peak_uv            PASS steps=1
  [checkpoint   6] probe success=100.0%  steps@success=1.0  library=0

curve (frozen probe at each checkpoint):
  after   0 tasks  success=100.0%  steps@success=1.0  skills=  0  depth=0
  after   6 tasks  success=100.0%  steps@success=1.0  skills=  0  depth=0

stream: {'n': 6, 'solved': 6, 'success_rate': 1.0, 'mean_steps_on_success': 1.0, 'mean_llm_calls': 1.0, 'mean_total_tokens': 1194.7, 'mean_memory_tokens': 0.0, 'mean_rig_calls': 5.83, 'wall_s': 0.6}
memory: {'kind': 'no-memory'}
ledger: {'stream': {'llm_calls': 6, 'total_tokens': 7168}, 'probe': {'llm_calls': 16, 'total_tokens': 18996}}
```

Notice the final `ledger` line: `stream` compute (6 calls) and `probe` compute
(16 calls across two 8-task checkpoints) are billed separately, so measuring an
arm more frequently never makes it look more expensive.

---

## 2. Build the derived report

```bash
python -m eda.cli report --runs "$OUT" --out "$OUT/report" --checkpoint 6
```

Output:

```text
# Experience-Distilling Agent — Results

2 runs. Arms and orderings: `no-memory` (1), `oracle-skills` (1)

All comparisons are paired on probe tasks and on ordering seed. An interval marked `*` excludes zero. Steps are averaged only over tasks **both** arms solved.

## Learning curves (frozen probe set)

| arm | 0 | 6 |
|---|---|---|
| `no-memory` | 100.0% | 100.0% |
| `oracle-skills` | 100.0% | 100.0% |

Library size over the same checkpoints:

- `oracle-skills`: 4.0, 4.0

## Paired comparisons

| comparison | success rate Δ | steps Δ (both solved) | tokens Δ | seeds sig. |
|---|---|---|---|---|
| skills vs no-memory | — | — | — | no shared orderings |
| skills vs recall | — | — | — | no shared orderings |
| recall vs no-memory | — | — | — | no shared orderings |
| oracle-skills vs no-memory | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +373.625 [+373.250, +373.875] * | 0/1 |

## Findings

1. The headline comparison could not be made: no ordering was run for both the skills arm and the memoryless floor.
2. **The hand-written oracle library also failed to help** (+0.0%). The shortfall is therefore not that the abstraction step produces bad skills — it is that a skill library does not pay on this environment. That distinction is invisible in a flat learned curve, which is why the arm exists.
```

Because the `reference` backend already scores 100% without memory, the report
automatically triggers its null-result branch — demonstrating that the findings
section is derived from the numbers rather than hard-coded for success.

Clean up when finished:

```bash
rm -rf "$OUT"
```
