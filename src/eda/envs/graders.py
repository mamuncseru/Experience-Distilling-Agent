"""Reference quantities and exact grading. Parent-side only.

Two jobs:

  1. Define every quantity a task can ask for, unambiguously, and publish those
     definitions to the agent verbatim in `DSP_SPEC`. This is deliberate. If a
     task said only "report the band power" the agent could implement a
     perfectly sound periodogram with a different normalisation and fail, and
     the benchmark would be quietly measuring FFT-convention guesswork instead
     of instrument-rule discovery. Pinning the definitions removes that
     confound and leaves the hidden rules as the only real difficulty.

  2. Grade. Pass/fail on a relative tolerance, with no numeric feedback -- see
     `signal_model.REF_CHANNEL` for why the agent gets a calibration tone
     instead of an error magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .signal_model import DEFAULT_RTOL, RigSpec, true_signal_uv

#: Injected verbatim into every task prompt. Keeping the agent-facing wording
#: and the reference implementations in one file is what stops them drifting
#: apart -- a divergence that would look exactly like agent failure.
DSP_SPEC = """\
DEFINITIONS -- these are specifications you must implement yourself, NOT
functions that exist. There is no `rms`, `detrend` or `band_power` in scope;
calling one is a NameError. Write the arithmetic inline or define your own
helpers.

x is the signal in microvolts, n its length, and fs the sample rate in Hz
(512.0). Follow these definitions exactly.

  rms(x)              sqrt(mean(x**2))
  peak_to_peak(x)     max(x) - min(x)
  detrend(x)          x minus its best-fit straight line, where the fit is
                      np.polyfit(t, x, 1) with t = arange(n)/fs in seconds
  band_power(x,lo,hi) with X = np.fft.rfft(x), f = np.fft.rfftfreq(n, 1/fs),
                      and P = (2.0 / n**2) * np.abs(X)**2, the sum of P over
                      every bin with lo <= f < hi
"""


# --------------------------------------------------------------- primitives

def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def peak_to_peak(x: np.ndarray) -> float:
    return float(np.max(x) - np.min(x))


def detrend(x: np.ndarray, fs: float) -> np.ndarray:
    t = np.arange(len(x), dtype=np.float64) / fs
    return x - np.polyval(np.polyfit(t, x, 1), t)


def band_power(x: np.ndarray, fs: float, lo: float, hi: float) -> float:
    n = len(x)
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    power = (2.0 / n**2) * np.abs(spectrum) ** 2
    return float(np.sum(power[(freqs >= lo) & (freqs < hi)]))


def channel_uv(spec: RigSpec, ch: int, n: int) -> np.ndarray:
    """The true microvolt signal a correct read pipeline would recover."""
    return true_signal_uv(spec, ch, n)


# ------------------------------------------------------------------ verdict

@dataclass(frozen=True)
class Verdict:
    ok: bool
    note: str

    def __bool__(self) -> bool:
        return self.ok


def grade(value, truth: float, rtol: float = DEFAULT_RTOL) -> Verdict:
    """Compare a returned scalar against the reference value.

    The note never contains the expected value, the returned value's distance
    from it, or any signed hint. An agent must fix its procedure, not tune its
    output.
    """
    try:
        got = float(value)
    except (TypeError, ValueError):
        return Verdict(False, f"solve() must return a real number, got {type(value).__name__}")

    if not np.isfinite(got):
        return Verdict(False, "solve() returned a non-finite value")

    denom = abs(truth) if abs(truth) > 0 else 1.0
    if abs(got - truth) / denom <= rtol:
        return Verdict(True, "correct")
    return Verdict(False, "incorrect value")
