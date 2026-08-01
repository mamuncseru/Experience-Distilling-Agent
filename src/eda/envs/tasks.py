"""Procedural task generation, tiers, and the four seed splits.

Two design rules are enforced here rather than left to care:

**Every family must be scale-sensitive.** A quantity like `dominant_freq`, or a
ratio of two bands on the *same* channel, is invariant to the calibration
constant and the gain -- so an agent that never discovers rules 3, 4 or 5 would
still pass it. Such a task looks like a hard task and grades like a free one,
which would quietly inflate exactly the number this project reports. Families
that cancel their own units are excluded, and `tests/test_tasks.py` asserts it
empirically rather than trusting the argument.

**Every task must be solvable.** Each candidate is run against the reference
implementation and discarded unless it grades correct. A bad parameter draw
would otherwise be scored as agent failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from . import graders as G
from . import reference as R
from .hidden import VALID_GAINS, RigCore
from .rig import DirectTransport, Rig
from .signal_model import (
    DEFAULT_RTOL,
    SAMPLE_RATE_HZ,
    ChannelSpec,
    RigSpec,
    reference_channel,
)

#: Analysis bands. Every task channel carries one component in each, so any
#: band is a legitimate request for any channel.
BANDS = ((4.0, 8.0), (8.0, 12.0), (12.0, 30.0), (30.0, 45.0))

#: Task channels. Channel 0 is the factory calibration tone and is never asked about.
TASK_CHANNELS = (1, 2, 3)

#: Tier -> (active hidden rules, acquisition lengths, gains allowed).
#:
#: The ladder below is the product of three measurements, not a design sketch.
#: Each rung adds exactly one *silent* rule, because the silent rules are what
#: this project measures.
#:
#:  - `units` exists because easy -> medium once activated rules 4 and 3
#:    together and the no-memory floor measured 0% on both. A library that
#:    learns from its own successes cannot bootstrap from 0%, and skills
#:    abstracted from `easy` ignore rules 3-5, so they are actively wrong higher
#:    up. `units` adds rule 4 alone, which is discoverable from the calibration
#:    tone: it reads high by exactly gain/cal, and cal_const supplies cal.
#:
#:  - Rule 2 sits at `hard` alone. It was originally at every tier, but `easy`
#:    tasks are gain-1 and never call set_gain, so it never fired there and
#:    `units` got rules 2 and 4 at once. Measured: units 0/12, with the model
#:    disarmed by rule 2 and never reaching the units question. It is a loud
#:    ordering constraint, not one of the silent traps, and at the bottom of the
#:    ladder it blocked every rung above.
#:
#:  - Gain 1 is excluded above `easy` so that set_gain always slews the PGA and
#:    rule 3 actually fires. `easy` disables rule 4, so the instrument reports
#:    microvolts directly and gain is forced to 1 -- dividing by a gain the
#:    hardware is ignoring would corrupt a correct answer.
#:
#: Rule 5 only bites at n >= 256, which is why `hard` pairs it with long
#: acquisitions rather than merely declaring itself hard.
TIERS = {
    "easy":   (frozenset({1}),             (64, 128),       (1,)),
    "units":  (frozenset({1, 4}),          (128, 256),      (2, 4, 8, 16, 32)),
    "medium": (frozenset({1, 3, 4}),       (128, 256, 512), (2, 4, 8, 16, 32)),
    "hard":   (frozenset({1, 2, 3, 4, 5}), (512, 1024),     (2, 4, 8, 16, 32)),
}

#: Tiers in increasing difficulty, for reporting.
TIER_ORDER = ("easy", "units", "medium", "hard")

#: Seed ranges, fixed so the splits cannot drift as the code changes.
SPLIT_SEED_BASE = {"dev": 0, "stream": 1000, "probe": 2000, "heldout_combo": 3000}

#: (tier, count) makeup of each split.
SPLIT_LAYOUT = {
    # `dev` is never reported, so it is sized for a usable headroom estimate in
    # the Phase 0 falsification probe. Running that probe on `probe` would burn
    # the frozen split's first read before the experiment even starts.
    "dev":           (("easy", 6), ("units", 12), ("medium", 11), ("hard", 11)),
    "stream":        (("easy", 8), ("units", 14), ("medium", 14), ("hard", 14)),
    "probe":         (("easy", 6), ("units", 8), ("medium", 8), ("hard", 8)),
    "heldout_combo": (("hard", 24),),
}


@dataclass(frozen=True)
class Family:
    name: str
    skills: frozenset[str]
    depth: int
    truth: Callable[[RigSpec, dict], float]
    prompt: Callable[[dict], str]
    two_channel: bool = False
    banded: bool = False


def _t_rms(spec, p):
    return G.rms(G.channel_uv(spec, p["ch"], p["n"]))


def _t_ptp(spec, p):
    return G.peak_to_peak(G.channel_uv(spec, p["ch"], p["n"]))


def _t_band(spec, p):
    return G.band_power(G.channel_uv(spec, p["ch"], p["n"]), SAMPLE_RATE_HZ, p["lo"], p["hi"])


def _t_detrended_rms(spec, p):
    return G.rms(G.detrend(G.channel_uv(spec, p["ch"], p["n"]), SAMPLE_RATE_HZ))


def _t_ch_ratio(spec, p):
    a = G.channel_uv(spec, p["ch_a"], p["n_a"])
    b = G.channel_uv(spec, p["ch_b"], p["n_b"])
    return G.rms(a) / G.rms(b)


def _t_detrended_band(spec, p):
    x = G.detrend(G.channel_uv(spec, p["ch"], p["n"]), SAMPLE_RATE_HZ)
    return G.band_power(x, SAMPLE_RATE_HZ, p["lo"], p["hi"])


def _t_detrended_ratio(spec, p):
    a = G.detrend(G.channel_uv(spec, p["ch_a"], p["n_a"]), SAMPLE_RATE_HZ)
    b = G.detrend(G.channel_uv(spec, p["ch_b"], p["n_b"]), SAMPLE_RATE_HZ)
    return G.rms(a) / G.rms(b)


def _t_band_ratio(spec, p):
    a = G.channel_uv(spec, p["ch_a"], p["n_a"])
    b = G.channel_uv(spec, p["ch_b"], p["n_b"])
    return (G.band_power(a, SAMPLE_RATE_HZ, p["lo"], p["hi"])
            / G.band_power(b, SAMPLE_RATE_HZ, p["lo"], p["hi"]))


FAMILIES = {
    f.name: f
    for f in (
        Family("rms_uv", frozenset({"read"}), 1, _t_rms,
               lambda p: f"Report rms(x) in microvolts for channel {p['ch']}, using the "
                         f"first {p['n']} samples acquired at gain {p['gain']}."),
        Family("peak_to_peak_uv", frozenset({"read"}), 1, _t_ptp,
               lambda p: f"Report peak_to_peak(x) in microvolts for channel {p['ch']}, using "
                         f"the first {p['n']} samples acquired at gain {p['gain']}."),
        Family("band_power", frozenset({"read", "band"}), 2, _t_band,
               lambda p: f"Report band_power(x, {p['lo']}, {p['hi']}) in microvolts squared for "
                         f"channel {p['ch']}, using the first {p['n']} samples at gain "
                         f"{p['gain']}.", banded=True),
        Family("detrended_rms", frozenset({"read", "detrend"}), 2, _t_detrended_rms,
               lambda p: f"Report rms(detrend(x)) in microvolts for channel {p['ch']}, using the "
                         f"first {p['n']} samples acquired at gain {p['gain']}."),
        Family("channel_rms_ratio", frozenset({"read", "multichannel"}), 2, _t_ch_ratio,
               lambda p: f"Report rms(x_a) / rms(x_b), where x_a is the first {p['n_a']} samples "
                         f"of channel {p['ch_a']} at gain {p['gain_a']} and x_b is the first "
                         f"{p['n_b']} samples of channel {p['ch_b']} at gain {p['gain_b']}.",
               two_channel=True),
        # ---- held-out combinations: each pairs two skills that never co-occur above
        Family("detrended_band_power", frozenset({"read", "detrend", "band"}), 3, _t_detrended_band,
               lambda p: f"Report band_power(detrend(x), {p['lo']}, {p['hi']}) in microvolts "
                         f"squared for channel {p['ch']}, using the first {p['n']} samples at "
                         f"gain {p['gain']}.", banded=True),
        Family("detrended_channel_ratio", frozenset({"read", "detrend", "multichannel"}), 3,
               _t_detrended_ratio,
               lambda p: f"Report rms(detrend(x_a)) / rms(detrend(x_b)), where x_a is the first "
                         f"{p['n_a']} samples of channel {p['ch_a']} at gain {p['gain_a']} and "
                         f"x_b is the first {p['n_b']} samples of channel {p['ch_b']} at gain "
                         f"{p['gain_b']}.",
               two_channel=True),
        Family("band_power_channel_ratio", frozenset({"read", "band", "multichannel"}), 3,
               _t_band_ratio,
               lambda p: f"Report band_power(x_a, {p['lo']}, {p['hi']}) / band_power(x_b, "
                         f"{p['lo']}, {p['hi']}), where x_a is the first {p['n_a']} samples of "
                         f"channel {p['ch_a']} at gain {p['gain_a']} and x_b is the first "
                         f"{p['n_b']} samples of channel {p['ch_b']} at gain {p['gain_b']}.",
               two_channel=True, banded=True),
    )
}

#: Families the library is allowed to learn from. Their non-`read` skills are
#: each seen alone and never together.
STREAM_FAMILIES = ("rms_uv", "peak_to_peak_uv", "band_power", "detrended_rms",
                   "channel_rms_ratio")
#: Families reserved for the compositional generalization test. Read once.
HELDOUT_FAMILIES = ("detrended_band_power", "detrended_channel_ratio",
                    "band_power_channel_ratio")

EASY_FAMILIES = ("rms_uv", "peak_to_peak_uv")


@dataclass(frozen=True)
class Task:
    task_id: str
    family: str
    tier: str
    split: str
    index: int
    prompt: str
    params: dict
    skills: frozenset[str]
    depth: int
    spec: RigSpec            # parent-side only
    rules: frozenset[int]    # parent-side only
    truth: float             # parent-side only
    rtol: float = DEFAULT_RTOL

    def public(self) -> dict:
        """Exactly what may cross into the sandbox. No spec, no truth, no rules."""
        return {"task_id": self.task_id, "prompt": self.prompt, "tier": self.tier}

    def new_core(self) -> RigCore:
        return RigCore(spec=self.spec, rules=self.rules)


# ------------------------------------------------------------- construction

def _initial_gains(rng, n_channels: int, requested: dict[int, int]) -> tuple[int, ...]:
    """Power-up gains, chosen to differ from what each task asks for.

    If a channel already sits at the gain the task wants, `set_gain` is a no-op
    and rule 3 never fires -- the same defect that made gain 1 unusable as a
    universal power-up value.
    """
    gains = []
    for ch in range(n_channels):
        options = [g for g in VALID_GAINS if g != requested.get(ch)]
        gains.append(int(rng.choice(options)))
    return tuple(gains)


def _make_spec(rng: np.random.Generator, seed: int) -> RigSpec:
    cals = rng.permutation(np.linspace(0.28, 0.62, 6))[: len(TASK_CHANNELS)]
    channels = [reference_channel()]
    for i in range(len(TASK_CHANNELS)):
        comps = tuple(
            (float(rng.uniform(lo + 0.5, hi - 0.5)), float(rng.uniform(20.0, 45.0)),
             float(rng.uniform(0, 2 * np.pi)))
            for lo, hi in BANDS
        )
        channels.append(ChannelSpec(
            components=comps,
            drift_uv_per_s=float(rng.uniform(0.0, 8.0)),
            noise_uv=float(rng.uniform(0.0, 1.5)),
            cal_base_uv_per_count=float(cals[i]),
        ))
    return RigSpec(channels=tuple(channels), seed=seed)


def _sample_params(rng, fam: Family, tier: str) -> dict:
    _, lengths, gains = TIERS[tier]
    p: dict = {}
    if fam.two_channel:
        a, b = rng.choice(TASK_CHANNELS, size=2, replace=False)
        p["ch_a"], p["ch_b"] = int(a), int(b)
        p["gain_a"], p["gain_b"] = int(rng.choice(gains)), int(rng.choice(gains))
        # Independent lengths, not one shared one. With equal lengths the two
        # reads accumulate identical thermal error, which cancels exactly in a
        # ratio -- making rule 5 untestable on every ratio family and silently
        # emptying them out of the hard tier.
        p["n_a"], p["n_b"] = int(rng.choice(lengths)), int(rng.choice(lengths))
    else:
        p["ch"] = int(rng.choice(TASK_CHANNELS))
        p["gain"] = int(rng.choice(gains))
        p["n"] = int(rng.choice(lengths))
    if fam.banded:
        lo, hi = BANDS[int(rng.integers(len(BANDS)))]
        p["lo"], p["hi"] = float(lo), float(hi)
    return p


def _is_discriminative(spec, rules, family: str, params: dict, truth: float) -> bool:
    """True if every *active* silent rule is load-bearing on this task.

    A task passes only if an agent that ignores rule 3, 4 or 5 gets it wrong.
    Without this the suite leaks free tasks into the hard tier: on the ratio
    families the two reads' calibration errors partly cancel, so a solution
    with rule 5 wrong still lands inside tolerance. Measured before this check
    existed, that was 39% of hard tasks -- tasks that advertise a rule they do
    not actually test.
    """
    candidates = [(frozenset({rule}), reader)
                  for rule, reader in R.RULE_SKIPPING_READERS.items()]
    # Rules must also be tested in combination. A task can be discriminative
    # against every single-rule error and still be free to an agent making two
    # that cancel -- which is exactly what happened at the medium tier.
    candidates += list(R.COMPENSATING_READERS.values())

    for needed, reader in candidates:
        if not needed <= rules:
            continue                              # not all active at this tier
        core = RigCore(spec=spec, rules=rules)
        try:
            got = R.solve(Rig(DirectTransport(core)), family, params, read=reader)
        except Exception:
            continue                              # a loud failure is discriminative
        if G.grade(got, truth).ok:
            return False
    return True


def _build_one(split: str, tier: str, index: int, families: tuple[str, ...]) -> Task:
    """Draw one task, resampling until it is both solvable and discriminative."""
    seed = SPLIT_SEED_BASE[split] + index
    rules, _, _ = TIERS[tier]

    for attempt in range(256):
        rng = np.random.default_rng([seed, attempt])
        fam = FAMILIES[str(rng.choice(families))]
        spec = _make_spec(rng, seed)
        params = _sample_params(rng, fam, tier)

        requested = {params[k.replace("gain", "ch")]: v
                     for k, v in params.items() if k.startswith("gain")}
        spec = replace(spec, initial_gains=_initial_gains(
            rng, spec.n_channels, requested))

        truth = float(fam.truth(spec, params))

        if not np.isfinite(truth) or abs(truth) < 1e-9:
            continue

        # Solvability: the canonical procedure must actually pass.
        core = RigCore(spec=spec, rules=rules)
        got = R.solve(Rig(DirectTransport(core)), fam.name, params)
        if not G.grade(got, truth).ok:
            continue

        # Discriminativeness: skipping any active rule must actually fail.
        if not _is_discriminative(spec, rules, fam.name, params, truth):
            continue

        return Task(
            task_id=f"{split}-{index:03d}",
            family=fam.name, tier=tier, split=split, index=index,
            prompt=fam.prompt(params), params=params,
            skills=fam.skills, depth=fam.depth,
            spec=spec, rules=rules, truth=truth,
        )
    raise RuntimeError(f"could not build a solvable task for {split}/{tier}/{index}")


def generate(split: str) -> list[Task]:
    """Build a split. Deterministic: same split, same tasks, always."""
    if split not in SPLIT_LAYOUT:
        raise KeyError(f"unknown split {split!r}; expected one of {list(SPLIT_LAYOUT)}")

    heldout = split == "heldout_combo"
    tasks, index = [], 0
    for tier, count in SPLIT_LAYOUT[split]:
        if heldout:
            families = HELDOUT_FAMILIES
        elif tier == "easy":
            families = EASY_FAMILIES
        else:
            families = STREAM_FAMILIES
        for _ in range(count):
            tasks.append(_build_one(split, tier, index, families))
            index += 1
    return tasks


def variant(task: Task, salt: int = 1) -> Task:
    """The same question asked of a *different* instrument.

    Identical family, identical arguments, identical tier and rules -- but a
    fresh `RigSpec`, so every channel's signal, drift and calibration constant
    differ and the correct answer is a different number.

    This is the skill-admission test. A candidate skill that passes its
    originating task proves nothing: it may have hardcoded the answer, or a
    constant only true of that instrument. Requiring it to pass the variant too
    is what distinguishes an abstraction from a cached result, and it is cheap
    because the reference already tells us the variant is solvable.
    """
    fam = FAMILIES[task.family]
    for attempt in range(64):
        rng = np.random.default_rng([task.index, salt, attempt, 7331])
        spec = _make_spec(rng, seed=task.spec.seed + 100_000 + salt * 1000 + attempt)
        requested = {task.params[k.replace("gain", "ch")]: v
                     for k, v in task.params.items() if k.startswith("gain")}
        spec = replace(spec, initial_gains=_initial_gains(
            rng, spec.n_channels, requested))
        truth = float(fam.truth(spec, task.params))
        if not np.isfinite(truth) or abs(truth) < 1e-9:
            continue
        # The variant's answer must be *decisively* different from the
        # original's, not merely outside tolerance. If the two happen to land
        # 1% apart, a skill that hardcoded the first answer fails the check by
        # a hair, and admission starts depending on the luck of the draw.
        if abs(truth - task.truth) / abs(task.truth) < 20 * task.rtol:
            continue
        core = RigCore(spec=spec, rules=task.rules)
        got = R.solve(Rig(DirectTransport(core)), fam.name, task.params)
        if not G.grade(got, truth).ok:
            continue
        return Task(
            task_id=f"{task.task_id}~v{salt}", family=task.family, tier=task.tier,
            split=task.split, index=task.index, prompt=task.prompt,
            params=task.params, skills=task.skills, depth=task.depth,
            spec=spec, rules=task.rules, truth=truth, rtol=task.rtol,
        )
    raise RuntimeError(f"could not build a variant for {task.task_id}")


def stream_order(seed: int) -> list[Task]:
    """The 50-task stream under one of the shuffled orderings."""
    tasks = generate("stream")
    perm = np.random.default_rng(seed).permutation(len(tasks))
    return [tasks[i] for i in perm]
