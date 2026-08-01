"""The agent loop: propose code, run it against the instrument, observe, retry.

One class serves every arm. The arms differ only in the `memory` object handed
in -- `None` for the no-memory floor, a trajectory store for `recall`, a skill
library for `skills`. Keeping the loop identical is what makes the comparison
between them a comparison of memory strategies rather than of scaffolds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .. import sandbox
from ..envs import graders as G
from ..textutil import approx_tokens, extract_code
from . import prompts


@dataclass
class Turn:
    step: int
    code: str
    observation: str
    solved: bool
    rig_calls: int
    exec_wall_s: float
    error: str | None = None


@dataclass
class TaskResult:
    task_id: str
    family: str
    tier: str
    split: str
    solved: bool
    steps: int                       # attempts used; == max_steps when unsolved
    turns: list[Turn] = field(default_factory=list)
    final_value: float | None = None
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rig_calls: int = 0
    memory_tokens: int = 0           # for the matched-budget contract
    wall_s: float = 0.0

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "turns"}
        d["turns"] = [t.__dict__ for t in self.turns]
        return d


class CoderAgent:
    def __init__(self, backend, max_steps: int = 6, temperature: float = 0.0,
                 timeout_s: float = 25.0, memory=None,
                 retry_temperature: float = 0.7) -> None:
        self.backend = backend
        self.max_steps = max_steps
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.memory = memory
        # Retries are sampled, the first attempt is not.
        #
        # Under greedy decoding a retry is a near-fixed point: the context grows
        # by one observation and the model regenerates essentially the same
        # code. Observed on the dev probe -- a model wrote a failing attempt and
        # then reproduced it byte-identically for four more, burning its whole
        # budget without exploring anything. The `seed` argument cannot help,
        # because it has no effect when do_sample is False.
        self.retry_temperature = retry_temperature

    def solve(self, task) -> TaskResult:
        started = time.time()
        memory_block, memory_tokens = self._recall(task)
        # Retrieved skills are described to the model as "already in scope".
        # This is what makes that true, and it is why composition works: the
        # agent calls a skill by name instead of pasting its body back in.
        preamble = self.memory.preamble(task) if self.memory is not None else ""

        result = TaskResult(
            task_id=task.task_id, family=task.family, tier=task.tier,
            split=task.split, solved=False, steps=0, memory_tokens=memory_tokens,
        )

        for step in range(self.max_steps):
            messages = prompts.build_messages(
                task, result.turns, self.max_steps, memory_block
            )
            temperature = self.temperature if step == 0 else max(
                self.temperature, self.retry_temperature)
            completion = self.backend.generate(
                messages, temperature=temperature, seed=step
            )
            result.llm_calls += 1
            result.prompt_tokens += completion.prompt_tokens
            result.completion_tokens += completion.completion_tokens

            code = extract_code(completion.text)
            runnable = f"{preamble}\n\n{code}" if preamble else code

            # A fresh instrument per attempt. Otherwise thermal state carries
            # across attempts and an attempt is no longer an independent trial.
            run = sandbox.run_code(runnable, task.new_core(), timeout_s=self.timeout_s)
            result.rig_calls += run.rig_calls
            result.steps = step + 1

            verdict = (G.grade(run.value, task.truth, task.rtol) if run.ok
                       else G.Verdict(False, "the code did not produce a value"))
            solved = bool(verdict.ok)

            result.turns.append(Turn(
                step=step, code=code,
                observation=prompts.observation(
                    run.feedback(), verdict.note, solved,
                    self.max_steps - step - 1, produced_value=run.ok,
                ),
                solved=solved, rig_calls=run.rig_calls, exec_wall_s=run.wall_s,
                error=run.error if not run.ok else None,
            ))

            if solved:
                result.solved = True
                result.final_value = run.value
                break

        result.wall_s = time.time() - started
        if self.memory is not None:
            self.memory.observe(task, result)
        return result

    def _recall(self, task) -> tuple[str | None, int]:
        if self.memory is None:
            return None, 0
        block = self.memory.retrieve(task)
        if not block:
            return None, 0
        return block, approx_tokens(block)
