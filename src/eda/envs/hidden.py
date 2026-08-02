"""The rig's hidden state machine — the answer key the agent may not read.

Everything the agent is *not* told lives here. The public surface it does see
is `eda.envs.rig`, whose docstrings are accurate as far as they go and silent
about all five behaviours below.

The five hidden rules, and the job each one does:

  1. `sample()` before `arm()` raises.                        (loud)
  2. `set_gain()` silently disarms the front-end.             (loud, but later)
  3. After a gain change the PGA has not slewed, so samples
     keep arriving at the *previous* gain until `settle()`.   (SILENT)
  4. `sample()` returns raw ADC counts, not microvolts:
     uv = counts * cal_const(ch) / gain.        (silent, but DOCUMENTED --
                                                 see API_DOC and the note below)
  5. Sampling self-heats the front-end and the calibration
     constant is temperature-dependent, so `cal_const()` must
     be read *after* the acquisition it describes.            (silent, intermittent)

Rules 3-5 are the ones that give this environment headroom. None of them is
visible in a single successful run; each has to be paid for in failed attempts,
and once paid for it collapses into a reusable function. That is the effect the
experiment measures.

Rules can be individually disabled to build the difficulty tiers, so the
benchmark can also show where a skill library *does not* pay.

**Rule 4 is documented in the manual, deliberately.** The rig's behaviour is
unchanged -- `sample` still returns counts and the conversion is still fatal to
get wrong -- but `API_DOC` now states it, because a real instrument manual
states its units. It was made explicit after the measurement below, and the
criterion was fixed in advance: the no-memory floor must be non-zero on at
least one tier above `easy`, with the ceiling still well clear of it.

The measurement that forced it: with rule 4 undocumented, no-memory
Qwen2.5-Coder-7B scored 0% on units, medium and hard at a 10-attempt budget,
while the `oracle-skills` ceiling scored 100/91/73% on the same tasks. A 72.5
point gap was available and the agent could not take the first step toward it,
so the library could never begin to grow. Rules 3 and 5 -- settling and thermal
drift -- remain undocumented, because those are behaviours a manual genuinely
would not mention, and they are what this project measures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .signal_model import RigSpec, true_signal_uv

#: Gains the programmable-gain amplifier accepts.
VALID_GAINS = (1, 2, 4, 8, 16, 32)

#: All five hidden rules. Tiers select subsets; see `eda.envs.tasks`.
ALL_RULES = frozenset({1, 2, 3, 4, 5})


class RigError(Exception):
    """Base class for faults reported by the instrument."""


class NotArmedError(RigError):
    """Raised when an acquisition is attempted on a disarmed front-end."""


@dataclass
class RigCore:
    """The instrument simulation. Deterministic given its `RigSpec`.

    Rule 5's constants are chosen so the effect is genuinely *intermittent*:
    at the grader's 0.5% relative tolerance a stale calibration constant is
    harmless for short reads and fatal for long ones. An agent that only ever
    tests with n=64 will conclude the rule does not exist, and will then be
    wrong on a task that asks for n=1024. That is deliberate — it is what
    makes the robust version of a skill worth more than the version that
    happened to pass once.
    """

    spec: RigSpec
    rules: frozenset[int] = ALL_RULES

    #: Degrees C of front-end self-heating per acquired sample.
    heat_c_per_sample: float = 4e-4
    #: Fractional change in the calibration constant per degree C.
    tempco_per_c: float = 6e-2
    #: Temperature at which `cal_base_uv_per_count` is defined.
    temp_ref_c: float = 25.0
    #: 16-bit signed ADC.
    adc_max: int = 32767

    calls: list[tuple[str, tuple]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rules = frozenset(self.rules)
        self.reset()

    # ---------------------------------------------------------------- state

    def reset(self) -> None:
        n = self.spec.n_channels
        self._armed = False
        self._settled = True
        self._temp_c = self.temp_ref_c
        # Power-up gains come from the spec. See RigSpec.initial_gains: a
        # uniform power-up gain of 1 lets a skipped `settle()` cancel a skipped
        # `/gain` exactly, which made the whole medium tier free.
        gains = self.spec.initial_gains or tuple(1 for _ in range(n))
        self._gain = {ch: int(gains[ch]) for ch in range(n)}
        self._prev_gain = dict(self._gain)
        self.calls = []

    def _effective_gain(self, ch: int) -> int:
        """The gain the analog front-end is *actually* at right now.

        Rule 3: a commanded gain does not take effect until the PGA settles.
        Until then the instrument keeps digitising at the old gain, and the
        data looks entirely reasonable.
        """
        if self._settled:
            return self._gain[ch]
        return self._prev_gain[ch]

    def _cal_now(self, ch: int) -> float:
        base = self.spec.channels[ch].cal_base_uv_per_count
        if 5 not in self.rules:
            return base
        return base * (1.0 + self.tempco_per_c * (self._temp_c - self.temp_ref_c))

    # --------------------------------------------------------- public verbs

    def arm(self) -> None:
        self._armed = True

    def settle(self) -> None:
        self._settled = True
        self._prev_gain = dict(self._gain)

    def set_gain(self, ch: int, g: int) -> None:
        self._check_channel(ch)
        if g not in VALID_GAINS:
            raise RigError(f"gain {g} not supported; use one of {list(VALID_GAINS)}")

        if 2 in self.rules:
            self._armed = False

        if g != self._gain[ch]:
            self._prev_gain[ch] = self._effective_gain(ch)
            self._gain[ch] = g
            if 3 in self.rules:
                self._settled = False

    def sample(self, ch: int, n: int) -> list[int]:
        """Digitise `n` samples of channel `ch` into raw ADC counts."""
        self._check_channel(ch)
        if 1 in self.rules and not self._armed:
            raise NotArmedError("front-end is not armed")

        gain = self._effective_gain(ch)

        # Rule 5: the acquisition itself heats the front-end, and digitisation
        # happens at the end of it. So the calibration constant that describes
        # this data is the one read *after* the call, not before.
        if 5 in self.rules:
            self._temp_c += n * self.heat_c_per_sample
        cal = self._cal_now(ch)

        # Rule 4 off (the `easy` tier): the instrument reports microvolts
        # directly, so gain and calibration drop out of the conversion and
        # rule 3 has nothing left to corrupt.
        if 4 not in self.rules:
            gain, cal = 1, 1.0

        uv = true_signal_uv(self.spec, ch, n)
        counts = np.rint(uv * gain / cal).astype(np.int64)
        counts = np.clip(counts, -self.adc_max - 1, self.adc_max)
        return [int(c) for c in counts]

    def cal_const(self, ch: int) -> float:
        self._check_channel(ch)
        if 4 not in self.rules:
            return 1.0
        return self._cal_now(ch)

    def status(self) -> dict:
        """Front-end status flags.

        `fe_state` is the only outward trace of rule 3, and it is deliberately
        oblique: 'tracking' means the PGA is still slewing. Discoverable by an
        agent that thinks to look, invisible to one that does not.
        """
        return {
            "armed": self._armed,
            "gain": dict(self._gain),
            "fe_state": "ready" if self._settled else "tracking",
            "sample_rate_hz": self.spec.sample_rate_hz,
            "n_channels": self.spec.n_channels,
        }

    # ------------------------------------------------------------ dispatch

    #: The only methods reachable from the agent side of the transport.
    EXPOSED = ("arm", "settle", "set_gain", "sample", "cal_const", "status")

    def call(self, method: str, /, *args, **kwargs):
        """Single entry point used by the sandbox transport.

        Every rig interaction funnels through here, which gives the runner an
        exact, un-spoofable count of instrument calls per task.
        """
        if method not in self.EXPOSED:
            raise RigError(f"unknown instrument command: {method!r}")
        self.calls.append((method, args))
        return getattr(self, method)(*args, **kwargs)

    def _check_channel(self, ch: int) -> None:
        if not isinstance(ch, (int, np.integer)) or isinstance(ch, bool):
            raise RigError(f"channel must be an int, got {type(ch).__name__}")
        if not 0 <= ch < self.spec.n_channels:
            raise RigError(
                f"channel {ch} out of range (0..{self.spec.n_channels - 1})"
            )
