# 03 · Anatomy of a skill

A skill is a real `.py` file plus a `.meta.json` file stored on disk by
`SkillStore`. Before anything reaches disk, it must pass the four-gate verifier
(`eda.library.verify.verify`), clear the trivial-wrapper filter, and survive
alpha-renamed AST curation (`eda.library.curate`).

---

## 1. Watch Gate 4 reject a memorized constant

A "skill" that returns its origin task's exact answer passes syntax, execution
and origin grading — and is caught by Gate 4, which re-runs the block on a
fresh variant instrument whose true answer is at least 10% away:

```python
from eda.envs import tasks as T
from eda.library.verify import verify

hard = next(t for t in T.generate("dev")
            if t.tier == "hard" and t.family == "rms_uv")

memorized_block = f"""
def cached_rms():
    \"\"\"Return the RMS.\"\"\"
    return {hard.truth!r}

def solve(rig):
    return cached_rms()
"""
adm_bad = verify(memorized_block, hard)
print("memorized:", adm_bad.ok, "|", adm_bad.reason)

real_block = f"""
def read_calibrated(ch, gain, n):
    \"\"\"Read n samples from ch in microvolts at the given gain.\"\"\"
    rig.set_gain(ch, gain)
    rig.settle()
    rig.arm()
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    k = rig.cal_const(ch)
    return raw * k / gain

def solve(rig):
    x = read_calibrated({hard.params['ch']}, {hard.params['gain']}, {hard.params['n']})
    return float(np.sqrt(np.mean(x ** 2)))
"""
adm_ok = verify(real_block, hard)
print("parameterized:", adm_ok.ok, "|", adm_ok.reason)
```

Output:

```text
memorized: False | returns its origin task's answer on a different instrument -- memorised, not abstracted
parameterized: True | verified on origin and variant
```

---

## 2. Rejecting trivial wrappers and deduplicating by AST

One-line pass-through wrappers (`arm_rig` calling `rig.arm()`) are rejected by
`is_trivial_wrapper` because they waste retrieval slots and induce harmful
calls on `easy` tasks. Meanwhile, `curate()` compares alpha-renamed AST
fingerprints so a skill re-derived under different variable names and a
different docstring collapses into one entry:

```python
import tempfile
from eda.library.skill import Skill, analyze, is_trivial_wrapper
from eda.library.store import SkillStore
from eda.library.curate import CurationPolicy, curate, fingerprint
from eda.library.oracle_lib import ORACLE_SKILLS

wrapper = 'def arm_rig():\n    """Arm."""\n    rig.arm()\n'
print("is_trivial_wrapper(arm_rig):", is_trivial_wrapper(wrapper, "arm_rig"))

with tempfile.TemporaryDirectory() as tmp:
    store = SkillStore(tmp)
    for sk in ORACLE_SKILLS():
        store.add(sk)

    dup_src = '''\
def acquire_uv(channel, g, count):
    """Different docstring and variable names, same logic."""
    rig.set_gain(channel, g)
    rig.settle()
    rig.arm()
    samples = np.asarray(rig.sample(channel, count), dtype=float)
    cal = rig.cal_const(channel)
    return samples * cal / g
'''
    p, c = analyze(dup_src, "acquire_uv", known=set())
    dup = Skill(name="acquire_uv", source=dup_src, description="duplicate",
                params=p, calls=c)
    store.add(dup)

    print("same fingerprint:",
          fingerprint(store.get("read_calibrated")) == fingerprint(dup))
    actions = curate(store, CurationPolicy())
    print("curate actions:", actions)
    print("active skills after curate:", [s.name for s in store.all()])
```

Output:

```text
is_trivial_wrapper(arm_rig): True
same fingerprint: True
curate actions: {'deduplicated': [{'name': 'read_calibrated', 'reason': 'duplicate of acquire_uv'}], 'deprecated': [], 'evicted': []}
active skills after curate: ['acquire_uv', 'band_power_uv', 'detrend_uv', 'rms_uv']
```

Curation never retires a skill that another active skill depends on
(`_depended_on`), preventing broken `NameError` imports at retrieval time.

Next: [04 · Run an experiment cell offline](experiment-cell.md).
