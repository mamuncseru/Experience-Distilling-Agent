"""The three memory strategies. This is where the arms actually differ.

Everything else -- prompt, loop, sandbox, grader, ledger -- is shared, so any
difference between the arms is attributable to what is remembered and how.

  `NoMemory`     nothing carried forward. The floor.
  `RecallMemory` raw successful trajectories, retrieved and truncated to a
                 token budget. Memory *without* abstraction.
  `SkillMemory`  verified, named, parameterized skills. The headline.

`RecallMemory` is the control that makes the headline claim falsifiable. Both
it and `SkillMemory` put retrieved text in the context; if `skills` wins only
because it puts *more* text there, that is a budget difference, not evidence
that abstraction helps. So `RecallMemory` is given the budget `SkillMemory`
actually spent and allowed to fill it with the best raw trajectories it has.

All three honour `frozen`. During probe evaluation the library is read-only:
no writes, no stat updates, no abstraction. Without that the frozen-probe
contract leaks -- the probe would teach the library, and the checkpoints would
no longer be measuring the same thing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..library import abstract as A
from ..textutil import approx_tokens
from ..library.retrieve import Retriever, top_k
from ..library.skill import extract_skill_calls


class NoMemory:
    name = "no-memory"
    frozen = True

    def retrieve(self, task) -> str | None:
        return None

    def preamble(self, task) -> str:
        return ""

    def observe(self, task, result) -> None:
        return None

    def stats(self) -> dict:
        return {"kind": self.name}


@dataclass
class RecallMemory:
    """Raw past solutions, retrieved verbatim. Memory without abstraction."""

    retriever: Retriever
    budget_tokens: int = 1200
    k: int = 3
    frozen: bool = False
    name: str = "recall"
    entries: list[tuple[str, str]] = field(default_factory=list)   # (prompt, code)

    def retrieve(self, task) -> str | None:
        if not self.entries:
            return None
        ranked = self.retriever.rank(task.prompt, [_Doc(p, c) for p, c in self.entries])
        chosen, used = [], 0
        for doc, _score in ranked[: self.k]:
            piece = f"Task: {doc.prompt}\nYour solution:\n```python\n{doc.code}\n```"
            cost = approx_tokens(piece)
            if used + cost > self.budget_tokens:
                continue
            chosen.append(piece)
            used += cost
        if not chosen:
            return None
        return ("Solutions you wrote for earlier tasks on this instrument:\n\n"
                + "\n\n".join(chosen))

    def preamble(self, task) -> str:
        return ""                      # trajectories are context, not code in scope

    def observe(self, task, result) -> None:
        if self.frozen or not result.solved or not result.turns:
            return
        self.entries.append((task.prompt, result.turns[-1].code))

    def stats(self) -> dict:
        return {"kind": self.name, "n_entries": len(self.entries),
                "budget_tokens": self.budget_tokens}


@dataclass
class _Doc:
    """Adapter so a trajectory can be ranked by the same retriever as a skill."""

    prompt: str
    code: str

    @property
    def name(self) -> str:
        return self.prompt[:40]

    @property
    def params(self) -> tuple:
        return ()

    @property
    def description(self) -> str:
        return self.prompt


class SkillMemory:
    """A growing library of verified, named, parameterized skills."""

    name = "skills"

    def __init__(self, store, retriever: Retriever, backend, k: int = 4,
                 frozen: bool = False, timeout_s: float = 25.0,
                 min_score: float = 0.0, policy=None,
                 min_steps_to_distil: int = 1) -> None:
        from ..library.curate import CurationPolicy

        # Distil only from tasks that could have taught something.
        #
        # An earlier version keyed this on attempt count -- "distil from
        # struggle" -- after a run whose two successes were first-attempt easy
        # tasks, produced six pass-through wrappers, and drove frozen-probe
        # success from 83% to 0%. That rule was over-fitted to the symptom. The
        # precise cause of that poisoning was the wrappers, which
        # `is_trivial_wrapper` now rejects directly.
        #
        # Keyed on attempts, the rule then blocked the case the library most
        # needs: a `units` task solved on the first attempt whose solution
        # *contains* the calibrated-read procedure. Measured -- six stream tasks
        # solved, one abstraction call, library empty.
        #
        # The real criterion is whether the task had anything to teach. A tier
        # with no silent rule active cannot have taught the agent about the
        # instrument, by construction: that is what makes `easy` the control.
        self.min_steps_to_distil = min_steps_to_distil
        self.silent_rules = frozenset({3, 4, 5})

        self.store = store
        self.retriever = retriever
        self.backend = backend
        self.k = k
        self.frozen = frozen
        self.timeout_s = timeout_s
        self.min_score = min_score
        self.policy = policy if policy is not None else CurationPolicy()
        self._offered: dict[str, list] = {}
        self.abstraction_calls = 0
        self.admitted = 0
        self.rejected: list[tuple[str, str]] = []
        self.curation_actions: list[dict] = []

    # ------------------------------------------------------------- retrieve

    def _select(self, task):
        skills = self.store.all()
        if not skills:
            return []
        chosen = top_k(self.retriever, task.prompt, skills, self.k, self.min_score)
        self._offered[task.task_id] = chosen
        if not self.frozen:
            for s in chosen:
                s.stats.retrieved += 1
                self.store.update(s)
        return chosen

    def retrieve(self, task) -> str | None:
        chosen = self._select(task)
        if not chosen:
            return None
        index = "\n".join(f"  {s.signature} — {s.description}" for s in chosen)
        return (
            "Your skill library. These functions are already defined and in "
            "scope for your code -- call them directly, do not redefine them:\n\n"
            f"{index}\n\n```python\n{self.store.render(chosen)}\n```"
        )

    def preamble(self, task) -> str:
        """Source prepended to the agent's code so retrieved skills really are
        in scope. Told to the agent and made true here, in one place."""
        chosen = self._offered.get(task.task_id) or []
        return self.store.render(chosen) if chosen else ""

    # -------------------------------------------------------------- observe

    def observe(self, task, result) -> None:
        # Pop before the frozen check. `retrieve` fills `_offered` on every
        # task including probe tasks, so returning early would leak an entry
        # per probe task per checkpoint and grow without bound across a run.
        offered = self._offered.pop(task.task_id, [])
        if self.frozen:
            return
        self._record_usage(offered, result)
        if self._worth_distilling(task, result):
            self._distil(task, result)

    def _worth_distilling(self, task, result) -> bool:
        if not (result.solved and result.turns):
            return False
        if result.steps < self.min_steps_to_distil:
            return False
        # Nothing solved on a tier with no silent rule active can encode
        # knowledge about the instrument -- only a restatement of its manual.
        return bool(getattr(task, "rules", frozenset()) & self.silent_rules)

    def _record_usage(self, offered, result) -> None:
        if not offered or not result.turns:
            return
        known = {s.name for s in offered}
        calls = extract_skill_calls(result.turns[-1].code, known)
        used = {name for name, _ in calls}
        for skill in offered:
            if skill.name in used:
                skill.stats.called += 1
                if result.solved:
                    skill.stats.solved_with += 1
                else:
                    skill.stats.failed_with += 1
                skill.stats.arg_tuples += [a for n, a in calls if n == skill.name]
            elif not result.solved:
                pass                    # offered but unused: not this skill's failure
            self.store.update(skill)

    def _distil(self, task, result) -> None:
        # No backend means retrieval-only: the library is fixed and must not
        # grow. That is the `oracle-skills` ceiling arm, whose whole point is a
        # hand-written library held constant from task 0.
        if self.backend is None:
            return
        preamble = self.preamble(task)
        solution = result.turns[-1].code
        if preamble:
            solution = preamble + "\n\n" + solution

        out = A.abstract(self.backend, task, solution, store=self.store,
                         timeout_s=self.timeout_s)
        self.abstraction_calls += out.llm_calls
        if not out.ok:
            self.rejected.append((task.task_id, out.admission.reason))
            return
        for skill in out.skills:
            self.store.add(skill)
            self.admitted += 1

        from ..library.curate import curate
        actions = curate(self.store, self.policy)
        if any(actions.values()):
            self.curation_actions.append({"after_task": task.task_id, **actions})

    def stats(self) -> dict:
        retired = {k: sum(len(a.get(k, [])) for a in self.curation_actions)
                   for k in ("deduplicated", "deprecated", "evicted")}
        return {"kind": self.name, "admitted": self.admitted,
                "rejected": len(self.rejected),
                "abstraction_calls": self.abstraction_calls,
                **retired, **self.store.stats()}
