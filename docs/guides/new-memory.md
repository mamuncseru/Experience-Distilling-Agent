# Adding a memory strategy

All five arms share the exact same `CoderAgent` loop, prompt format, sandbox,
grader, and `CallLedger`. They differ only in the memory object constructed by
`experiment.build_memory` (`src/eda/experiment.py`).

---

## The memory interface

A memory strategy implements four methods and two attributes (see
`src/eda/agents/memory.py`):

```python
class MyMemory:
    name = "my-memory"
    frozen: bool = False

    def retrieve(self, task) -> str | None:
        """Text injected into the agent's system/user prompt, or None."""
        ...

    def preamble(self, task) -> str:
        """Optional Python source prepended before the agent's code in the
        sandbox (e.g. definitions of retrieved skills). Return '' if none."""
        return ""

    def observe(self, task, result) -> None:
        """Called after each task completes. MUST be a no-op when self.frozen
        is True (after cleaning up any per-task scratch state)."""
        if self.frozen:
            return
        ...

    def stats(self) -> dict:
        """JSON-serialisable summary recorded at every checkpoint."""
        return {"kind": self.name}
```

### Contracts your memory must uphold

1. **Honour `self.frozen`.** During `evaluate_frozen`, `memory.frozen` is set
   to `True`. Your `observe()` must not write to disk, mutate skill statistics,
   or call the LLM. If `retrieve()` stashes per-task state (like
   `SkillMemory._offered`), pop it *before* the `if self.frozen: return` check
   so probe tasks do not leak memory across checkpoints.
2. **Bill every LLM call through the shared backend.** If your memory makes
   extra LLM calls (e.g. abstraction or reflection), use the `backend` passed
   into `build_memory` — it is already wrapped in `LedgeredBackend(backend,
   ledger)`, so every token is automatically charged to the active ledger scope.
3. **Never inspect `task.spec`, `task.truth`, or `task.rules` during
   retrieval.** Only `task.prompt`, `task.task_id`, and `task.tier` are public
   at inference time.

---

## Wire it into the runner and CLI

1. Add a branch in `build_memory` (`src/eda/experiment.py`):

   ```python
   if arm == "my-memory":
       return MyMemory(...)
   ```

2. Add `"my-memory"` to `ARMS` in `src/eda/cli.py`.
3. Add a test in `tests/test_experiment.py` confirming that `evaluate_frozen`
   leaves your memory state unchanged and that `run_arm` completes with
   `ReferenceBackend`.
