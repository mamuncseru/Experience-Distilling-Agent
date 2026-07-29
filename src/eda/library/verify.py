"""Skill admission. Nothing enters the library unverified.

A candidate must clear four gates:

  1. **Parses**, and defines the functions it claims to.
  2. **Runs** in the sandbox without raising.
  3. **Reproduces the origin task's answer** when driven through its own
     `solve`.
  4. **Reproduces a *variant* task's answer** -- same family, same arguments,
     a different instrument, and an answer at least 10% away.

Gate 4 is the one that matters and the one usually missing. Gates 1-3 are all
passed by a "skill" that simply returns the constant its originating task
happened to need, or that bakes in a calibration constant true only of that
rig. Such a skill looks perfect in the library index, inflates the reuse rate,
and then fails silently on every later task. Requiring it to work on an
instrument it has never seen is what makes the word "abstraction" mean
something here.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import sandbox
from ..envs import graders as G
from ..envs import tasks as T
from .skill import defined_functions


@dataclass(frozen=True)
class Admission:
    ok: bool
    reason: str
    origin_value: float | None = None
    variant_value: float | None = None

    def __bool__(self) -> bool:
        return self.ok


def verify(block: str, task, timeout_s: float = 25.0,
           n_variants: int = 1) -> Admission:
    """Check a candidate `block` (skill definitions plus a `solve`) for admission."""
    try:
        names = defined_functions(block)
    except SyntaxError as exc:
        return Admission(False, f"does not parse: {exc}")

    if "solve" not in names:
        return Admission(False, "block defines no solve(rig)")
    if len(names) < 2:
        return Admission(False, "block defines no reusable function besides solve")

    origin = sandbox.run_code(block, task.new_core(), timeout_s=timeout_s)
    if not origin.ok:
        return Admission(False, f"failed on its own task: {_why(origin)}")
    if not G.grade(origin.value, task.truth, task.rtol).ok:
        return Admission(False, "wrong answer on its own task",
                         origin_value=origin.value)

    for salt in range(1, n_variants + 1):
        try:
            var = T.variant(task, salt=salt)
        except RuntimeError:
            return Admission(False, "could not construct a variant to test against")

        run = sandbox.run_code(block, var.new_core(), timeout_s=timeout_s)
        if not run.ok:
            return Admission(False, f"failed on a fresh instrument: {_why(run)}",
                             origin_value=origin.value)
        if not G.grade(run.value, var.truth, var.rtol).ok:
            return Admission(
                False,
                "returns its origin task's answer on a different instrument "
                "-- memorised, not abstracted",
                origin_value=origin.value, variant_value=run.value,
            )

    return Admission(True, "verified on origin and variant",
                     origin_value=origin.value)


def _why(run) -> str:
    if run.timed_out:
        return "timed out"
    if run.error:
        return run.error.strip().splitlines()[-1][:160]
    if run.value_repr is not None:
        return f"returned {run.value_repr}, not a number"
    return "no value"
