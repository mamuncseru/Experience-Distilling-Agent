# 02 · Tasks, tiers and the discriminative check

A benchmark only measures rule discovery if skipping a rule actually causes a
task to fail. In this tutorial you inspect all four fixed-seed splits and
verify — by executing deliberately broken readers across all 144 tasks — that
every silent rule is fatal exactly where it is active.

---

## 1. Inspect the four splits

```python
from eda.envs import tasks as T

for split in ("dev", "stream", "probe", "heldout_combo"):
    ts = T.generate(split)
    counts = {}
    for t in ts:
        counts[t.tier] = counts.get(t.tier, 0) + 1
    print(f"{split:14s} total={len(ts):2d}  {counts}")
```

Output:

```text
dev            total=40  {'easy': 6, 'units': 12, 'medium': 11, 'hard': 11}
stream         total=50  {'easy': 8, 'units': 14, 'medium': 14, 'hard': 14}
probe          total=30  {'easy': 6, 'units': 8, 'medium': 8, 'hard': 8}
heldout_combo  total=24  {'hard': 24}
```

Each split draws from a disjoint seed range (`SPLIT_SEED_BASE`: `0`, `1000`,
`2000`, `3000`), so the task sets never overlap and never drift across runs.

---

## 2. Verify discriminativeness by execution

`src/eda/envs/reference.py` defines one reader per silent rule that skips only
that rule (`RULE_SKIPPING_READERS`). Let's run all four readers across all 144
tasks:

```python
from eda.envs import tasks as T, reference as R, graders as G
from eda.envs.rig import DirectTransport, Rig

all_tasks = [t for s in ("dev", "stream", "probe", "heldout_combo")
             for t in T.generate(s)]
print(f"Total tasks across 4 splits: {len(all_tasks)}")

readers = [
    ("correct", R.read_calibrated),
    ("skips rule 4", R.RULE_SKIPPING_READERS[4]),
    ("skips rule 3", R.RULE_SKIPPING_READERS[3]),
    ("skips rule 5", R.RULE_SKIPPING_READERS[5]),
]
for label, reader in readers:
    row = []
    for tier in T.TIER_ORDER:
        subset = [t for t in all_tasks if t.tier == tier]
        passed = 0
        for t in subset:
            try:
                got = R.solve(Rig(DirectTransport(t.new_core())),
                              t.family, t.params, read=reader)
                passed += int(G.grade(got, t.truth).ok)
            except Exception:
                pass
        row.append(f"{tier}={passed}/{len(subset)} ({passed/len(subset):.0%})")
    print(f"{label:14s} " + "  ".join(row))
```

Output:

```text
Total tasks across 4 splits: 144
correct        easy=20/20 (100%)  units=34/34 (100%)  medium=33/33 (100%)  hard=57/57 (100%)
skips rule 4   easy=20/20 (100%)  units=0/34 (0%)  medium=0/33 (0%)  hard=0/57 (0%)
skips rule 3   easy=20/20 (100%)  units=34/34 (100%)  medium=0/33 (0%)  hard=0/57 (0%)
skips rule 5   easy=20/20 (100%)  units=34/34 (100%)  medium=33/33 (100%)  hard=0/57 (0%)
```

Look at the staircase of zeros:

- `easy` is the control tier (100% for every reader).
- `units` drops to **0%** without rule 4.
- `medium` drops to **0%** without rule 3.
- `hard` drops to **0%** without rule 5.

The generator also rejects any task passed by `COMPENSATING_READERS` (skipping
both rule 3 and rule 4 simultaneously), which previously made the medium tier
free when every channel powered up at gain 1.

Next: [03 · Anatomy of a skill](anatomy-of-a-skill.md).
