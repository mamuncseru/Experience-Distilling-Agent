"""Ground-truth analog signal model for the `rig` environment.

Parent-side only. This module describes what the instrument is *actually*
measuring, in physical units (microvolts), and is shared by two consumers:

  - `hidden.RigCore`, which digitises it through the instrument's quirks;
  - `graders`, which computes the correct answer from it directly.

It must never become importable from the agent's sandbox. An agent holding
this could compute every answer analytically without touching the instrument,
which would make the whole experiment vacuous. The isolation contract in
ROADMAP.md is what keeps that from happening; see `eda.sandbox`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Longest acquisition the rig will ever be asked for. Noise is pre-generated
#: to this length so that a channel's samples are identical no matter how the
#: agent chunks its reads.
MAX_SAMPLES = 4096

#: Acquisition rate, in Hz. Fixed across all tasks and public to the agent.
SAMPLE_RATE_HZ = 512.0

#: Relative tolerance every grader compares against.
#:
#: This number is load-bearing, not arbitrary. It has to sit above the noise
#: floor a correct procedure leaves behind (ADC quantisation, which contributes
#: on the order of 1e-5 relative once a task aggregates over samples) and below
#: the error each silent hidden rule introduces (rule 3 costs a factor of the
#: gain ratio; rule 5 costs 0.6-1.2% on long acquisitions). Widen it and rule 5
#: stops biting; tighten it and correct solutions start failing on quantisation.
DEFAULT_RTOL = 5e-3


#: Channel 0 of every rig is a factory calibration tone with a documented,
#: exactly-known amplitude. It is the agent's only legitimate way to validate a
#: read pipeline end-to-end without being told any task's answer.
#:
#: This is what lets the grader stay pass/fail. Give the agent a numeric error
#: instead and it can rescale its answer until it lands inside tolerance,
#: passing without ever fixing the bug -- which would inflate the success rate
#: with exactly the behaviour the experiment is trying to detect.
#:
#: It does not make the environment easy. Rule 5 is length-dependent, so an
#: agent that validates against the tone at n=64 sees a clean pass and still
#: fails a task that asks for n=1024.
REF_CHANNEL = 0
REF_TONE_HZ = 10.0
REF_TONE_RMS_UV = 100.0


def reference_channel() -> "ChannelSpec":
    """The factory calibration tone. Noiseless, driftless, exactly 100 uV RMS."""
    return ChannelSpec(
        components=((REF_TONE_HZ, REF_TONE_RMS_UV * np.sqrt(2.0), 0.0),),
        drift_uv_per_s=0.0,
        noise_uv=0.0,
        cal_base_uv_per_count=0.4,
    )


@dataclass(frozen=True)
class ChannelSpec:
    """The physical truth of one input channel.

    `components` are (frequency_hz, amplitude_uv, phase_rad) triples summed to
    form the signal. `drift_uv_per_s` adds a linear ramp, which is what the
    drift-correction tasks exist to remove. `cal_base_uv_per_count` is the
    channel's ADC scale at the reference temperature.
    """

    components: tuple[tuple[float, float, float], ...]
    drift_uv_per_s: float = 0.0
    noise_uv: float = 0.0
    cal_base_uv_per_count: float = 0.5


@dataclass(frozen=True)
class RigSpec:
    """A complete instrument configuration: every channel, plus a noise seed.

    `initial_gains` is the PGA setting each channel powers up at. It is not
    cosmetic. With every channel powering up at gain 1, an agent that skips
    rule 3 reads at gain 1, and if it also skips the `/gain` in rule 4 the two
    errors cancel *exactly* -- `counts * cal / 1` is the right answer. Measured
    before this existed: that doubly-wrong procedure passed **100% of medium
    tasks**, so the tier tested nothing and its measured success was an
    artefact. Powering up at an arbitrary gain removes the cancellation.
    """

    channels: tuple[ChannelSpec, ...]
    seed: int = 0
    sample_rate_hz: float = SAMPLE_RATE_HZ
    initial_gains: tuple[int, ...] = ()

    @property
    def n_channels(self) -> int:
        return len(self.channels)


def true_signal_uv(spec: RigSpec, ch: int, n: int) -> np.ndarray:
    """Return the first `n` samples of channel `ch`, in microvolts.

    Acquisition is triggered, so a read always begins at t=0. That makes a
    task's correct answer a pure function of (spec, ch, n) and keeps grading
    independent of how many times the agent happened to sample.
    """
    if not 0 <= ch < spec.n_channels:
        raise IndexError(f"channel {ch} out of range (0..{spec.n_channels - 1})")
    if not 0 < n <= MAX_SAMPLES:
        raise ValueError(f"n must be in 1..{MAX_SAMPLES}, got {n}")

    cs = spec.channels[ch]
    t = np.arange(n, dtype=np.float64) / spec.sample_rate_hz

    out = np.zeros(n, dtype=np.float64)
    for freq_hz, amp_uv, phase_rad in cs.components:
        out += amp_uv * np.sin(2.0 * np.pi * freq_hz * t + phase_rad)
    out += cs.drift_uv_per_s * t

    if cs.noise_uv:
        out += _noise(spec.seed, ch, cs.noise_uv)[:n]
    return out


def _noise(seed: int, ch: int, scale_uv: float) -> np.ndarray:
    """Pre-generated per-channel noise, stable across chunk sizes."""
    rng = np.random.default_rng([seed, ch])
    return rng.standard_normal(MAX_SAMPLES) * scale_uv
