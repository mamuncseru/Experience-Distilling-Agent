"""The instrument's public API — everything the agent is allowed to see.

The docstrings here are the whole of the agent's documentation, and they are
written the way real instrument manuals actually are: accurate as far as they
go, and silent about the ordering, unit and calibration rules that decide
whether an answer is right. Those live in `eda.envs.hidden` and are discovered
only by experiment.

`Rig` holds no state. Every call is marshalled through a transport to a
`RigCore` that lives outside the sandbox, so the agent cannot reach the state
machine by introspection even in principle.
"""

from __future__ import annotations

from typing import Any, Protocol

# Re-exported so agent code can `except NotArmedError` without importing from
# the hidden module.
from .hidden import NotArmedError, RigError, VALID_GAINS  # noqa: F401


class Transport(Protocol):
    """Carries one instrument command to the simulation and returns its result."""

    def call(self, method: str, /, *args: Any, **kwargs: Any) -> Any: ...


class DirectTransport:
    """In-process transport. For tests and the oracle only.

    The agent never gets this one — it would put the state machine inside the
    sandbox, where a determined solver could read the answer key off the
    object graph. `eda.sandbox` supplies a pipe-backed transport instead.
    """

    def __init__(self, core) -> None:
        self._core = core

    def call(self, method: str, /, *args: Any, **kwargs: Any) -> Any:
        return self._core.call(method, *args, **kwargs)


class Rig:
    """A multi-channel signal acquisition instrument."""

    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def arm(self) -> None:
        """Arm the acquisition front-end."""
        return self._t.call("arm")

    def settle(self) -> None:
        """Block until the analog front-end reports settled."""
        return self._t.call("settle")

    def set_gain(self, ch: int, g: int) -> None:
        """Set the programmable-gain amplifier for channel `ch`.

        `g` must be one of 1, 2, 4, 8, 16, 32.
        """
        return self._t.call("set_gain", ch, g)

    def sample(self, ch: int, n: int) -> list[int]:
        """Return `n` consecutive samples from channel `ch`.

        Acquisition is triggered and always begins at t=0.
        """
        return self._t.call("sample", ch, n)

    def cal_const(self, ch: int) -> float:
        """Return the calibration constant for channel `ch`, in uV per count."""
        return self._t.call("cal_const", ch)

    def status(self) -> dict:
        """Return a dict of front-end status flags."""
        return self._t.call("status")


#: Verbatim documentation injected into the agent's prompt. This is the entire
#: public description of the instrument; keeping it in one constant makes it
#: impossible to leak extra hints into a prompt template by accident.
API_DOC = """\
You are operating a multi-channel signal acquisition instrument through the
object `rig`. Its API:

    rig.arm()                 Arm the acquisition front-end.
    rig.settle()              Block until the analog front-end reports settled.
    rig.set_gain(ch, g)       Set the programmable-gain amplifier for channel
                              ch. g must be one of 1, 2, 4, 8, 16, 32.
    rig.sample(ch, n)         Return n consecutive samples from channel ch, as
                              raw signed ADC counts. Acquisition is triggered
                              and always begins at t=0.
    rig.cal_const(ch)         Return the calibration constant for channel ch,
                              in uV per count.
    rig.status()              Return a dict of front-end status flags.

UNITS. `sample` returns ADC counts, not microvolts. To convert:

    microvolts = counts * rig.cal_const(ch) / gain

where `gain` is the programmable-gain amplifier setting in force for that
channel. Getting this wrong is silent: the numbers look entirely reasonable and
are off by a constant factor.

Exceptions `RigError` and `NotArmedError` are in scope. `numpy` is available
as `np`. The instrument is deterministic: the same commands in the same order
always produce the same data.

CALIBRATION REFERENCE. Channel 0 is a factory calibration tone: a pure 10.0 Hz
sinusoid of exactly 100.0 uV RMS, with no noise and no drift. It is guaranteed
by the manufacturer and is not part of any measurement task. Use it to check
that a reading procedure recovers a known answer before trusting that procedure
on a channel whose answer you do not know.

The manual is terse and the instrument has behaviours it does not document.
Verify your assumptions against the instrument rather than trusting them.
"""
