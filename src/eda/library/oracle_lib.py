"""The hand-written ideal library — the `oracle-skills` ceiling arm.

These are the skills a perfect abstraction step would have produced: the four
atomic procedures, correctly encoding all five hidden rules, available from
task 0 and never changing.

The arm is excluded from headline numbers. It exists to make a null result
interpretable. If the learned library shows no gain, that has two very
different causes which look identical in a flat curve:

  - the abstraction step is producing bad skills, or
  - skills do not help on this environment at all.

Running the same agent against a known-good library separates them. If the
oracle also fails to beat `no-memory`, the problem is the premise, not the
implementation -- and that is worth reporting either way.

They are deliberately *atomic* rather than one function per task family. A
library of whole-task solutions would score well and prove nothing, because
composition is exactly what the held-out combinations test.
"""

from __future__ import annotations

from .skill import Skill, analyze

READ_CALIBRATED = '''\
def read_calibrated(ch, gain, n):
    """Read n samples of a channel in microvolts at the given gain."""
    rig.set_gain(ch, gain)
    rig.settle()
    rig.arm()
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    k = rig.cal_const(ch)
    return raw * k / gain
'''

RMS_UV = '''\
def rms_uv(x):
    """Root-mean-square of a microvolt signal."""
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))
'''

DETREND_UV = '''\
def detrend_uv(x, fs=512.0):
    """Remove the best-fit straight line from a microvolt signal."""
    x = np.asarray(x, dtype=float)
    t = np.arange(len(x), dtype=float) / fs
    return x - np.polyval(np.polyfit(t, x, 1), t)
'''

BAND_POWER_UV = '''\
def band_power_uv(x, lo, hi, fs=512.0):
    """Power of a microvolt signal within [lo, hi) Hz, in microvolts squared."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    power = (2.0 / n ** 2) * np.abs(spectrum) ** 2
    return float(np.sum(power[(freqs >= lo) & (freqs < hi)]))
'''

_DEFS = [
    ("read_calibrated", READ_CALIBRATED,
     "Read a channel in microvolts at a given gain, handling arming, settling "
     "and calibration"),
    ("rms_uv", RMS_UV, "Root-mean-square amplitude of a microvolt signal"),
    ("detrend_uv", DETREND_UV,
     "Remove the linear drift from a microvolt signal"),
    ("band_power_uv", BAND_POWER_UV,
     "Power of a microvolt signal within a frequency band, in microvolts squared"),
]


def ORACLE_SKILLS() -> list[Skill]:
    skills, known = [], set()
    for name, source, description in _DEFS:
        params, calls = analyze(source, name, known=known)
        skills.append(Skill(name=name, source=source, description=description,
                            params=params, calls=calls, origin_task="oracle"))
        known.add(name)
    return skills
