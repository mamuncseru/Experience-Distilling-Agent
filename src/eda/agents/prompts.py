"""Prompt assembly. One place, so arms cannot differ by accident.

Every arm -- no-memory, recall, skills -- builds its context through this
module. The only thing that varies between them is the `memory_block` string.
That is deliberate: if each arm formatted its own prompt, a wording difference
would sit inside the measured effect and nobody could tell it from the effect
itself.
"""

from __future__ import annotations

from ..envs.graders import DSP_SPEC
from ..envs.rig import API_DOC

SYSTEM = (
    "You are an experimental physicist operating a laboratory instrument through "
    "a Python API. You are careful, you verify assumptions against the hardware "
    "before trusting them, and you reason from evidence in the data rather than "
    "from what the manual implies."
)

CONTRACT = """\
Write Python that defines exactly this function:

    def solve(rig):
        ...
        return value      # a single float

`rig` and `np` (numpy) are already in scope -- do not import them, and do not
import anything else. Anything you print goes to stdout and is returned to you,
so printing intermediate values is a good way to test a hypothesis about the
instrument. Reply with a single ```python code block and nothing else.

You have {max_steps} attempts. An attempt is scored only on the value `solve`
returns; you are told whether it was correct, but never what the correct value
was.
"""


def build_messages(task, history, max_steps: int, memory_block: str | None = None):
    """Assemble the chat for one attempt.

    `history` is the list of prior `Turn`s on this task, replayed as real
    assistant/user turns so the model sees its own code and what the instrument
    said back.
    """
    opening = [API_DOC, DSP_SPEC]
    if memory_block:
        opening.append(memory_block)
    opening.append(f"TASK. {task.prompt}")
    opening.append(CONTRACT.format(max_steps=max_steps))

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n\n".join(opening)},
    ]
    for turn in history:
        messages.append({"role": "assistant", "content": f"```python\n{turn.code}\n```"})
        messages.append({"role": "user", "content": turn.observation})
    return messages


def observation(exec_feedback: str, verdict_note: str, solved: bool,
                attempts_left: int) -> str:
    lines = [exec_feedback, f"verdict: {'CORRECT' if solved else verdict_note}"]
    if not solved:
        lines.append(
            f"{attempts_left} attempt(s) left. The value is wrong, so a "
            f"step in your procedure is wrong. Channel 0 carries a known "
            f"100.0 uV RMS 10 Hz tone -- checking your procedure against it "
            f"will tell you whether the fault is in how you read the "
            f"instrument or in what you computed afterwards."
        )
    return "\n".join(lines)
