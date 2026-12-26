# Roadmap

The project is built in phases, and each measurement is recorded before the
next phase begins. The full living plan is
[`ROADMAP.md`](https://github.com/mamuncseru/Experience-Distilling-Agent/blob/main/ROADMAP.md)
in the repository.

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Scaffold, `rig` simulation, task generator, exact graders | ✅ Done |
| 0f | Falsification probe (`no-memory` floor & `oracle-skills` ceiling on `dev`) | ✅ Done |
| 1 | Sandboxed executor, `LLMBackend` (`mock` / `reference` / `hf`), `CallLedger`, runner | ✅ Done |
| 2 | Baselines: `no-memory` floor and matched-budget `recall` control | ✅ Done |
| 3 | Skill library: abstraction, 4-gate verification, disk store, embeddings, `oracle-skills` | ✅ Done |
| 4 | Curation: alpha-renamed AST dedup, utility deprecation, size cap, `skills-no-curation` | ✅ Done |
| 5 | Full experiment: 50 tasks × multiple orderings × 5 arms on frozen `probe` | 🚧 `seed=1` done; additional orderings & `heldout_combo` pending |
| 6 | Analysis: paired bootstrap CIs, per-tier breakdown, memorization audit, negative transfer | ✅ Built and tested |
| 7 | LoRA distillation stretch: weights vs. retrieval vs. both at matched exposure | ⏳ Not started |
| 8 | Report generator: Markdown + JSON with derived findings and null-result branches | ✅ Built and tested |

---

## Defects caught by execution

Several bugs were found by running deliberately broken readers and inspecting
live trajectories. Each would have silently distorted the headline result:

1. **Scale-invariant families & gain-1 power-up (Phase 0).** `dominant_freq`
   and same-channel band ratios cancelled gain and calibration; gain 1 never
   slewed the PGA; equal lengths on two-channel ratios cancelled thermal drift
   on 39% of hard tasks. All three were fixed and are now enforced by
   `_is_discriminative` in `src/eda/envs/tasks.py`.
2. **The free-medium-tier compensating-error bug.** A live trajectory skipped
   both `settle()` (rule 3) and `/gain` (rule 4); at power-up gain 1, the two
   errors cancelled exactly and passed **100% of medium tasks**. Each channel
   now powers up at a gain guaranteed to differ from the task's requested gain,
   and `COMPENSATING_READERS` is checked during generation and in `pytest`.
3. **Cold start & documenting rule 4 (Phase 0f).** With rule 4 undocumented,
   `no-memory` scored 0% on `units`, `medium` and `hard` while `oracle-skills`
   scored 85.0% overall (+72.5 pts). Documenting the unit conversion in
   `API_DOC` raised the floor on `units` so the library can bootstrap while
   leaving rules 3 and 5 undocumented.
4. **Trivial wrappers & distillation gating.** Early smoke runs abstracted
   1-line wrappers (`arm_rig`, `set_gain`) from `easy` tasks that poisoned
   retrieval and drove probe accuracy from 83% to 0%. `is_trivial_wrapper` now
   rejects pass-through wrappers, and `SkillMemory._worth_distilling` only
   distils from tasks where at least one silent rule (`3, 4, 5`) is active.

## Next steps

- Finish the remaining shuffled orderings (`seeds 2–5`) for all five arms so
  the Phase 5 curve has multi-ordering variance and paired CIs across seeds.
- Run the once-read `heldout_combo` evaluation to test compositional
  generalization on unseen skill pairs.
- Optionally execute Phase 7 (LoRA distillation vs. skill library vs. both).
