"""Tests pinning the rig's five hidden rules.

These are the load-bearing tests of the whole project. If a rule silently stops
biting, the environment loses its headroom and every downstream number becomes
a measurement of nothing. Each test therefore asserts not just that the rule
fires, but that its error is large enough to fail a grader while a correct
procedure stays comfortably inside tolerance.
"""

import numpy as np
import pytest

from eda.envs import (
    ChannelSpec,
    DirectTransport,
    NotArmedError,
    Rig,
    RigCore,
    RigError,
    RigSpec,
    true_signal_uv,
)
from eda.envs.signal_model import DEFAULT_RTOL

SPEC = RigSpec(
    channels=(
        ChannelSpec(components=((10.0, 50.0, 0.0), (23.0, 18.0, 1.1)),
                    drift_uv_per_s=3.0, noise_uv=0.8, cal_base_uv_per_count=0.5),
        ChannelSpec(components=((41.0, 120.0, 0.4),), cal_base_uv_per_count=0.31),
    ),
    seed=7,
)


def build(rules=frozenset({1, 2, 3, 4, 5})):
    core = RigCore(spec=SPEC, rules=rules)
    return core, Rig(DirectTransport(core))


def read_calibrated(rig, ch, gain, n):
    """The canonical procedure: the ~12 lines that encode all five rules.

    This is what a successful agent is expected to converge on and store as a
    skill. It exists here as the environment's solvability proof.
    """
    rig.set_gain(ch, gain)
    rig.settle()                      # rule 3
    rig.arm()                         # rule 2
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    k = rig.cal_const(ch)             # rule 5: after the acquisition
    return raw * k / gain             # rule 4


def rel_rms_err(got, want):
    return abs(_rms(got) - _rms(want)) / _rms(want)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=float)))))


# --------------------------------------------------------------- solvability

@pytest.mark.parametrize("ch", [0, 1])
@pytest.mark.parametrize("gain", [1, 2, 8, 32])
@pytest.mark.parametrize("n", [64, 256, 1024])
def test_canonical_procedure_recovers_truth(ch, gain, n):
    """The environment must be solvable, at every gain and length, well inside
    tolerance. Without this the benchmark measures an impossible task."""
    _, rig = build()
    got = read_calibrated(rig, ch, gain, n)
    want = true_signal_uv(SPEC, ch, n)
    assert rel_rms_err(got, want) < DEFAULT_RTOL / 5


# ------------------------------------------------------------------- rule 1

def test_rule1_sample_before_arm_raises():
    _, rig = build()
    with pytest.raises(NotArmedError):
        rig.sample(0, 8)


def test_rule1_can_be_disabled_for_the_easy_tier():
    _, rig = build(rules={4})
    assert len(rig.sample(0, 8)) == 8


# ------------------------------------------------------------------- rule 2

def test_rule2_set_gain_disarms():
    _, rig = build()
    rig.arm()
    rig.sample(0, 8)                  # fine
    rig.set_gain(0, 8)
    with pytest.raises(NotArmedError):
        rig.sample(0, 8)


def test_rule2_absent_when_disabled():
    _, rig = build(rules={1, 3, 4, 5})
    rig.arm()
    rig.set_gain(0, 8)
    rig.sample(0, 8)                  # must not raise


# ------------------------------------------------------------------- rule 3

def test_rule3_unsettled_data_is_silently_at_the_previous_gain():
    """The trap: no exception, plausible numbers, wrong by the gain ratio."""
    core, rig = build()
    rig.arm()
    rig.sample(0, 32)                 # establishes gain 1 as effective
    rig.set_gain(0, 8)
    rig.arm()                         # satisfies rule 2 but not rule 3
    stale = np.asarray(rig.sample(0, 256), dtype=float)
    got = stale * rig.cal_const(0) / 8

    want = true_signal_uv(SPEC, 0, 256)
    err = rel_rms_err(got, want)
    assert err > 0.5, f"rule 3 must be fatal, got {err:.3%}"
    # ...and the only outward trace is one oblique status flag.
    assert core.status()["fe_state"] == "tracking"


def test_rule3_settle_clears_it():
    core, rig = build()
    rig.set_gain(0, 8)
    rig.settle()
    assert core.status()["fe_state"] == "ready"
    rig.arm()
    got = np.asarray(rig.sample(0, 256), dtype=float) * rig.cal_const(0) / 8
    assert rel_rms_err(got, true_signal_uv(SPEC, 0, 256)) < DEFAULT_RTOL / 5


# ------------------------------------------------------------------- rule 4

def test_rule4_counts_are_not_microvolts():
    _, rig = build()
    rig.set_gain(0, 4)
    rig.settle()
    rig.arm()
    raw = np.asarray(rig.sample(0, 256), dtype=float)
    want = true_signal_uv(SPEC, 0, 256)
    # Treating counts as uV is off by cal/gain -- here roughly 8x.
    assert rel_rms_err(raw, want) > 0.5


# ------------------------------------------------------------------- rule 5

@pytest.mark.parametrize(
    "n,should_bite",
    [(64, False), (128, False), (256, True), (512, True), (1024, True)],
)
def test_rule5_is_intermittent_by_acquisition_length(n, should_bite):
    """Reading cal_const *before* the acquisition is harmless on short reads
    and fatal on long ones. An agent that only tests with n=64 will conclude
    the rule does not exist -- which is the point."""
    _, rig = build()
    rig.set_gain(0, 8)
    rig.settle()
    rig.arm()
    k_early = rig.cal_const(0)        # the wrong order
    raw = np.asarray(rig.sample(0, n), dtype=float)
    got = raw * k_early / 8

    err = rel_rms_err(got, true_signal_uv(SPEC, 0, n))
    assert (err > DEFAULT_RTOL) == should_bite, f"n={n}: err={err:.4%}"


def test_rule5_absent_when_disabled():
    _, rig = build(rules={1, 2, 3, 4})
    rig.arm()
    before = rig.cal_const(0)
    rig.sample(0, 2048)
    assert rig.cal_const(0) == before


# ------------------------------------------------- determinism and dispatch

def test_triggered_acquisition_always_starts_at_zero():
    _, rig = build()
    rig.arm()
    assert rig.sample(0, 16) == rig.sample(0, 16)


def test_reset_restores_initial_state():
    core, rig = build()
    rig.set_gain(0, 32)
    rig.arm()
    rig.sample(0, 512)
    core.reset()
    assert core.status() == RigCore(spec=SPEC).status()


def test_two_cores_with_the_same_spec_agree():
    _, a = build()
    _, b = build()
    a.arm(); b.arm()
    assert a.sample(1, 128) == b.sample(1, 128)


def test_dispatch_refuses_unexposed_attributes():
    core, _ = build()
    for hidden_name in ("_cal_now", "_effective_gain", "reset", "spec"):
        with pytest.raises(RigError):
            core.call(hidden_name)


def test_dispatch_logs_every_instrument_call():
    core, rig = build()
    rig.arm()
    rig.sample(0, 8)
    rig.cal_const(0)
    assert [m for m, _ in core.calls] == ["arm", "sample", "cal_const"]


def test_bad_gain_and_bad_channel_are_reported():
    _, rig = build()
    with pytest.raises(RigError):
        rig.set_gain(0, 3)
    with pytest.raises(RigError):
        rig.set_gain(9, 8)
    rig.arm()
    with pytest.raises(RigError):
        rig.sample(9, 8)
