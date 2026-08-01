"""Tests for the task suite's two guarantees: solvable, and discriminative.

The discriminativeness tests are the ones that matter. A benchmark where some
"hard" tasks can be passed without discovering the rules they advertise
reports a success rate that is partly free, and every downstream comparison
inherits the error. These assert empirically -- by actually running agents that
skip each rule -- rather than trusting the generator's own filter.
"""

import pytest

from eda.envs import graders as G
from eda.envs import reference as R
from eda.envs import tasks as T
from eda.envs.rig import DirectTransport, Rig

SPLITS = ("dev", "stream", "probe", "heldout_combo")


@pytest.fixture(scope="module")
def suites():
    return {s: T.generate(s) for s in SPLITS}


def run(task, read=R.read_calibrated):
    core = task.new_core()
    return R.solve(Rig(DirectTransport(core)), task.family, task.params, read=read)


# ----------------------------------------------------------- shape and splits

def test_split_sizes_and_tier_layout(suites):
    assert len(suites["stream"]) == 50
    assert len(suites["probe"]) == 30
    for split, layout in T.SPLIT_LAYOUT.items():
        counts = {}
        for t in suites[split]:
            counts[t.tier] = counts.get(t.tier, 0) + 1
        assert counts == {tier: n for tier, n in layout}


def test_generation_is_deterministic(suites):
    for split in SPLITS:
        again = T.generate(split)
        assert [t.task_id for t in again] == [t.task_id for t in suites[split]]
        assert [t.truth for t in again] == [t.truth for t in suites[split]]


def test_task_ids_are_unique_across_splits(suites):
    ids = [t.task_id for s in SPLITS for t in suites[s]]
    assert len(ids) == len(set(ids))


def test_medium_and_hard_always_command_a_real_gain_change(suites):
    """Gain 1 is the power-up state, so set_gain(ch, 1) never slews the PGA and
    rule 3 would not fire."""
    for split in SPLITS:
        for t in suites[split]:
            if t.tier == "easy":
                continue
            gains = [v for k, v in t.params.items() if k.startswith("gain")]
            assert gains and all(g != 1 for g in gains), t.task_id


# ------------------------------------------------------------- solvability

@pytest.mark.parametrize("split", SPLITS)
def test_reference_solves_every_task(split, suites):
    for t in suites[split]:
        assert G.grade(run(t), t.truth, t.rtol).ok, f"{t.task_id} ({t.family})"


# --------------------------------------------------------- discriminativeness

@pytest.mark.parametrize("split", SPLITS)
def test_every_active_silent_rule_is_load_bearing(split, suites):
    """Skipping rule 3, 4 or 5 must fail every task where that rule is active.

    Without the generator's discriminativeness filter this failed on 39% of
    hard tasks: on the ratio families the two reads' thermal errors cancelled
    in the quotient, so a solution with rule 5 wrong still landed in tolerance.
    """
    for t in suites[split]:
        for rule, reader in R.RULE_SKIPPING_READERS.items():
            if rule not in t.rules:
                continue
            try:
                got = run(t, read=reader)
            except Exception:
                continue                          # a loud failure is discriminative
            assert not G.grade(got, t.truth, t.rtol).ok, (
                f"{t.task_id} ({t.family}, {t.tier}) passes while ignoring rule {rule}"
            )


def test_easy_tier_is_deliberately_free(suites):
    """The easy tier disables rules 3-5, so every rule-skipping reader passes.

    This is not a defect. It is the control: if the skill library shows a large
    gain on `easy`, it is measuring something other than rule discovery.
    """
    easy = [t for t in suites["stream"] if t.tier == "easy"]
    assert easy
    for t in easy:
        for reader in R.RULE_SKIPPING_READERS.values():
            assert G.grade(run(t, read=reader), t.truth, t.rtol).ok


def test_no_family_is_scale_invariant():
    """A family whose answer survives a wrong calibration cannot test rules 3-5."""
    for t in T.generate("dev") + T.generate("heldout_combo"):
        if t.tier == "easy":
            continue
        assert not G.grade(run(t, read=R.read_ignoring_units), t.truth, t.rtol).ok


# ------------------------------------------------------ compositional holdout

def test_stream_never_co_occurs_two_non_read_skills(suites):
    for t in suites["stream"]:
        assert len(t.skills - {"read"}) <= 1, f"{t.task_id} leaks a skill pair"


def test_heldout_requires_pairs_absent_from_stream(suites):
    stream_pairs = {
        frozenset(p)
        for t in suites["stream"]
        for p in [t.skills - {"read"}]
        if len(p) > 1
    }
    assert stream_pairs == set()

    seen = set()
    for t in suites["heldout_combo"]:
        pair = t.skills - {"read"}
        assert len(pair) == 2, t.task_id
        assert frozenset(pair) not in stream_pairs
        seen.add(frozenset(pair))
    assert len(seen) == 3, "all three held-out skill pairs must be represented"


def test_stream_covers_each_atomic_skill_alone(suites):
    covered = set()
    for t in suites["stream"]:
        covered |= t.skills
    assert {"read", "band", "detrend", "multichannel"} <= covered


# ------------------------------------------------------------- leak control

def test_public_view_carries_no_answer(suites):
    for t in suites["stream"][:5]:
        pub = t.public()
        assert set(pub) == {"task_id", "prompt", "tier"}
        blob = repr(pub)
        assert "truth" not in blob and str(t.truth) not in blob
        for forbidden in ("cal_base", "components", "rules"):
            assert forbidden not in blob


def test_stream_order_permutes_without_changing_the_set(suites):
    a = T.stream_order(1)
    b = T.stream_order(2)
    base = {t.task_id for t in suites["stream"]}
    assert {t.task_id for t in a} == base
    assert {t.task_id for t in b} == base
    assert [t.task_id for t in a] != [t.task_id for t in b]


# ------------------------------------------------------------- the tier ladder

def test_each_tier_adds_exactly_one_silent_rule():
    """The ladder exists because of a measurement: with easy -> medium adding
    rules 4 and 3 at once, the no-memory floor was 0% on medium and hard, and a
    library that learns from its own successes cannot bootstrap from 0%."""
    silent = [
        (tier, sorted(T.TIERS[tier][0] & {3, 4, 5}))
        for tier in T.TIER_ORDER
    ]
    assert silent == [
        ("easy", []),
        ("units", [4]),
        ("medium", [3, 4]),
        ("hard", [3, 4, 5]),
    ]


def test_rule_2_is_confined_to_the_hard_tier():
    """Rule 2 is a loud ordering constraint, not one of the silent traps this
    project measures. With it active at every tier it never fired on `easy`
    (gain-1 tasks never call set_gain), so `units` introduced rules 2 and 4 at
    once and measured 0/12 -- the model was disarmed by rule 2 and never
    reached the units question at all."""
    for tier in ("easy", "units", "medium"):
        assert 2 not in T.TIERS[tier][0], f"rule 2 leaked into {tier}"
    assert 2 in T.TIERS["hard"][0]


def test_the_ladder_is_strictly_nested():
    rules = [T.TIERS[t][0] for t in T.TIER_ORDER]
    for lower, higher in zip(rules, rules[1:]):
        assert lower < higher, "each tier must strictly extend the one below it"


def test_units_tier_tests_rule_4_and_only_rule_4(suites):
    """Rule 4 must be fatal there; rules 3 and 5 must not fire at all, or the
    tier is not the single-rule stepping stone it exists to be."""
    units = [t for t in suites["stream"] if t.tier == "units"]
    assert units
    for t in units:
        assert not G.grade(run(t, read=R.read_ignoring_units), t.truth, t.rtol).ok
        assert G.grade(run(t, read=R.read_without_settling), t.truth, t.rtol).ok
        assert G.grade(run(t, read=R.read_with_early_cal), t.truth, t.rtol).ok


def test_no_task_is_free_to_compensating_errors(suites):
    """Rules must be discriminative in COMBINATION, not just one at a time.

    An unsettled read arrives at the power-up gain; if that gain were 1 and the
    agent also skipped the /gain, the two errors would cancel exactly. Found in
    a live trajectory -- the model wrote it, passed a medium task, and had
    understood neither rule. Measured before RigSpec.initial_gains existed, it
    passed 100% of medium tasks.
    """
    for split in SPLITS:
        for t in suites[split]:
            for needed, reader in R.COMPENSATING_READERS.values():
                if not needed <= t.rules:
                    continue
                try:
                    got = run(t, read=reader)
                except Exception:
                    continue
                assert not G.grade(got, t.truth, t.rtol).ok, (
                    f"{t.task_id} ({t.family}, {t.tier}) is free to compensating errors")


def test_power_up_gain_never_equals_the_requested_gain(suites):
    """Otherwise set_gain is a no-op and rule 3 never fires."""
    for split in SPLITS:
        for t in suites[split]:
            if t.tier == "easy" or not t.spec.initial_gains:
                continue
            for key, gain in t.params.items():
                if not key.startswith("gain"):
                    continue
                ch = t.params[key.replace("gain", "ch")]
                assert t.spec.initial_gains[ch] != gain, t.task_id
