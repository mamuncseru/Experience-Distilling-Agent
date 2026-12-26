# 01 · Meet the rig

In this tutorial you drive the simulated instrument (`Rig`) directly, trip one
of its silent hidden rules, inspect the only outward clue in `status()`, and
verify your reading procedure against the factory calibration tone on channel 0.

---

## 1. Pick a `medium` task and read it two ways

A `medium` task activates rules 1 (arm before sample), 3 (PGA must settle after
a gain change) and 4 (ADC counts → microvolts). Let's compare the canonical
reader against a reader that skips `settle()`:

```python
from eda.envs import tasks as T, reference as R, graders as G
from eda.envs.rig import DirectTransport, Rig

med = next(t for t in T.generate("dev")
           if t.tier == "medium" and t.family == "rms_uv")
print("task:", med.task_id, med.tier, med.family)
print("prompt:", med.prompt)
print("truth:", round(med.truth, 4))

# Correct read (calls settle() after set_gain())
rig = Rig(DirectTransport(med.new_core()))
correct = R.solve(rig, med.family, med.params)
print("correct:", round(correct, 4), "grade:", G.grade(correct, med.truth).ok)

# Skipping settle() — rule 3 fails silently
rig_s = Rig(DirectTransport(med.new_core()))
no_settle = R.solve(rig_s, med.family, med.params,
                    read=R.RULE_SKIPPING_READERS[3])
print("no settle (rule 3):", round(no_settle, 4),
      "grade:", G.grade(no_settle, med.truth).ok)
```

Output:

```text
task: dev-023 medium rms_uv
prompt: Report rms(x) in microvolts for channel 1, using the first 512 samples acquired at gain 2.
truth: 47.0735
correct: 47.071 grade: True
no settle (rule 3): 94.1461 grade: False
```

Notice what happened when `settle()` was skipped: **no exception was raised**.
The instrument returned 512 plausible integer ADC counts digitized at the
previous gain, producing `94.1461 µV` (exactly 2× off).

---

## 2. Inspect `status()` and the calibration tone

The manual does not explain rule 3, but two legitimate diagnostics exist on the
public API:

1. `rig.status()["fe_state"]` reports `"tracking"` while the PGA is slewing and
   `"ready"` once `settle()` completes.
2. Channel 0 carries a factory calibration tone of **100.0 µV RMS** with zero
   noise and zero drift.

```python
# 1. Status flag before and after settle()
rig_st = Rig(DirectTransport(med.new_core()))
rig_st.set_gain(med.params["ch"], med.params["gain"])
print("status before settle:", rig_st.status()["fe_state"])
rig_st.settle()
print("status after settle: ", rig_st.status()["fe_state"])

# 2. Check our read procedure on channel 0
rig_cal = Rig(DirectTransport(med.new_core()))
x0 = R.read_calibrated(rig_cal, 0, 4, 128)
print("ch0 tone RMS (expected 100.0):", round(G.rms(x0), 4))
```

Output:

```text
status before settle: tracking
status after settle:  ready
ch0 tone RMS (expected 100.0): 100.0002
```

In real runs, agent code never gets `DirectTransport` — `eda.sandbox.run_code`
runs it in a separate process behind a pipe so `RigCore` is unreachable.

Next: [02 · Tasks, tiers and the discriminative check](tasks-and-tiers.md).
