"""The canonical correct procedure, and the rule-skipping variants. Parent-side only.

Serves four purposes:

  1. **Solvability guarantee.** The generator runs `solve()` on every candidate
     task and discards any the reference cannot pass. Without this, a bad
     parameter draw yields a task no correct agent could solve, scored as agent
     failure.
  2. **Discriminative guarantee.** The generator also runs the rule-skipping
     readers below, and discards any task that a reader ignoring an *active*
     hidden rule still passes. This is what stops a task from being labelled
     hard and graded free -- see `tasks._is_discriminative`.
  3. **The `oracle-skills` ceiling arm.** These functions handed to an agent as
     a pre-built library at task 0 are the best a perfect library could do.
  4. **Documentation of the target.** `read_calibrated` is the ~12 lines the
     experiment asks whether an agent can discover, name and reuse.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from . import graders as G
from .signal_model import SAMPLE_RATE_HZ

Reader = Callable[..., np.ndarray]


def read_calibrated(rig, ch: int, gain: int, n: int) -> np.ndarray:
    """Return n samples of channel `ch` in microvolts.

    Encodes four of the five hidden rules. Every line is load-bearing: drop
    `settle()` and the data silently arrives at the previous gain; drop the
    re-`arm()` and it raises; read `cal_const` before `sample` and long
    acquisitions come back off by a percent or two.
    """
    rig.set_gain(ch, gain)
    rig.settle()                                  # rule 3
    rig.arm()                                     # rule 2 (set_gain disarmed us)
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    k = rig.cal_const(ch)                         # rule 5: after the acquisition
    return raw * k / gain                         # rule 4


# ------------------------------------------------------- rule-skipping readers

def read_ignoring_units(rig, ch, gain, n):
    """Skips rule 4: treats raw ADC counts as microvolts."""
    rig.set_gain(ch, gain)
    rig.settle()
    rig.arm()
    return np.asarray(rig.sample(ch, n), dtype=float)


def read_without_settling(rig, ch, gain, n):
    """Skips rule 3: never waits for the PGA to slew."""
    rig.set_gain(ch, gain)
    rig.arm()
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    return raw * rig.cal_const(ch) / gain


def read_with_early_cal(rig, ch, gain, n):
    """Skips rule 5: reads the calibration constant before the acquisition."""
    rig.set_gain(ch, gain)
    rig.settle()
    rig.arm()
    k = rig.cal_const(ch)
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    return raw * k / gain


def read_unsettled_without_gain(rig, ch, gain, n):
    """Skips rule 3 *and* the gain division, so the two errors can cancel.

    The compensating-error path. An unsettled read arrives at the power-up
    gain; if that gain is 1 and the agent also forgets to divide by the gain it
    asked for, `counts * cal` is exactly right. Found in a live trajectory --
    the model wrote this, passed a medium task, and had understood neither
    rule. Measured across the suite it passed **100% of medium tasks**.

    `RigSpec.initial_gains` is what closes it; this reader is what proves the
    hole stays closed.
    """
    rig.arm()
    rig.set_gain(ch, gain)
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    return raw * rig.cal_const(ch)


#: Hidden rule -> a reader that ignores exactly that rule. Used to prove each
#: rule is load-bearing on each task where it is active.
RULE_SKIPPING_READERS: dict[int, Reader] = {
    3: read_without_settling,
    4: read_ignoring_units,
    5: read_with_early_cal,
}

#: Readers that get two rules wrong in ways that could cancel. Testing rules
#: one at a time is not enough: a task can be discriminative against every
#: single-rule error and still be free to an agent making two.
COMPENSATING_READERS: dict[str, tuple[frozenset[int], Reader]] = {
    "unsettled_without_gain": (frozenset({3, 4}), read_unsettled_without_gain),
}


# ------------------------------------------------------------ family solvers

_FS = SAMPLE_RATE_HZ


def _rms_uv(read, rig, p):
    return G.rms(read(rig, p["ch"], p["gain"], p["n"]))


def _peak_to_peak_uv(read, rig, p):
    return G.peak_to_peak(read(rig, p["ch"], p["gain"], p["n"]))


def _band_power(read, rig, p):
    return G.band_power(read(rig, p["ch"], p["gain"], p["n"]), _FS, p["lo"], p["hi"])


def _detrended_rms(read, rig, p):
    return G.rms(G.detrend(read(rig, p["ch"], p["gain"], p["n"]), _FS))


def _channel_rms_ratio(read, rig, p):
    a = read(rig, p["ch_a"], p["gain_a"], p["n_a"])
    b = read(rig, p["ch_b"], p["gain_b"], p["n_b"])
    return G.rms(a) / G.rms(b)


def _detrended_band_power(read, rig, p):
    x = G.detrend(read(rig, p["ch"], p["gain"], p["n"]), _FS)
    return G.band_power(x, _FS, p["lo"], p["hi"])


def _detrended_channel_ratio(read, rig, p):
    a = G.detrend(read(rig, p["ch_a"], p["gain_a"], p["n_a"]), _FS)
    b = G.detrend(read(rig, p["ch_b"], p["gain_b"], p["n_b"]), _FS)
    return G.rms(a) / G.rms(b)


def _band_power_channel_ratio(read, rig, p):
    a = read(rig, p["ch_a"], p["gain_a"], p["n_a"])
    b = read(rig, p["ch_b"], p["gain_b"], p["n_b"])
    return G.band_power(a, _FS, p["lo"], p["hi"]) / G.band_power(b, _FS, p["lo"], p["hi"])


SOLVERS = {
    "rms_uv": _rms_uv,
    "peak_to_peak_uv": _peak_to_peak_uv,
    "band_power": _band_power,
    "detrended_rms": _detrended_rms,
    "channel_rms_ratio": _channel_rms_ratio,
    "detrended_band_power": _detrended_band_power,
    "detrended_channel_ratio": _detrended_channel_ratio,
    "band_power_channel_ratio": _band_power_channel_ratio,
}


def solve(rig, family: str, params: dict, read: Reader = read_calibrated) -> float:
    """Solve `family` on `rig`, optionally through a rule-skipping reader."""
    return float(SOLVERS[family](read, rig, params))
