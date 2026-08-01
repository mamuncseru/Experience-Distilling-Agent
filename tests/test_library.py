"""Tests for the skill schema, the on-disk store and retrieval."""

import pytest

from eda.library.retrieve import LexicalRetriever, top_k
from eda.library.skill import (
    Skill,
    SkillStats,
    analyze,
    call_graph_depth,
    docstring_of,
    extract_skill_calls,
)
from eda.library.store import SkillStore

READ = '''\
def read_calibrated(ch, gain, n):
    """Read n samples from a channel in microvolts at the given gain."""
    rig.set_gain(ch, gain)
    rig.settle()
    rig.arm()
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    return raw * rig.cal_const(ch) / gain
'''

BAND = '''\
def band_power_uv(ch, gain, n, lo, hi):
    """Power of a channel within a frequency band, in microvolts squared."""
    x = read_calibrated(ch, gain, n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / 512.0)
    return float(np.sum(((2.0 / len(x) ** 2) * np.abs(X) ** 2)[(f >= lo) & (f < hi)]))
'''


def make(name, source, description, known=None):
    params, calls = analyze(source, name, known=known)
    return Skill(name=name, source=source, description=description,
                 params=params, calls=calls, origin_task="stream-001")


@pytest.fixture
def store(tmp_path):
    st = SkillStore(tmp_path / "lib")
    st.add(make("read_calibrated", READ, "Read a channel in microvolts at a gain"))
    st.add(make("band_power_uv", BAND, "Power of a channel in a frequency band",
                known={"read_calibrated"}))
    return st


# ------------------------------------------------------------ AST analysis

def test_analyze_extracts_the_signature():
    params, _ = analyze(BAND, "band_power_uv")
    assert params == ("ch", "gain", "n", "lo", "hi")


def test_call_graph_ignores_builtins():
    """Without the `known` filter every len() and float() becomes an edge and
    composition depth stops measuring anything."""
    _, unfiltered = analyze(BAND, "band_power_uv")
    assert "len" in unfiltered and "float" in unfiltered

    _, calls = analyze(BAND, "band_power_uv", known={"read_calibrated"})
    assert calls == ("read_calibrated",)


def test_analyze_rejects_source_without_the_function():
    with pytest.raises(ValueError):
        analyze("def other(): pass", "read_calibrated")


def test_docstring_is_recovered():
    assert docstring_of(READ, "read_calibrated").startswith("Read n samples")


def test_composition_depth(store):
    assert store.composition_depth() == 2
    assert call_graph_depth({}) == 0


def test_call_graph_depth_survives_a_cycle():
    a = Skill(name="a", source="", description="", calls=("b",))
    b = Skill(name="b", source="", description="", calls=("a",))
    assert call_graph_depth({"a": a, "b": b}) >= 1        # terminates


# ------------------------------------------------- the memorization audit

def test_extract_skill_calls_records_argument_values():
    known = {"read_calibrated", "band_power_uv"}
    calls = extract_skill_calls(
        "a = read_calibrated(1, 8, 512)\nb = read_calibrated(2, 4, 1024)", known)
    assert calls == [("read_calibrated", "(1, 8, 512)"),
                     ("read_calibrated", "(2, 4, 1024)")]


def test_computed_arguments_are_distinguishable_from_literals():
    calls = extract_skill_calls("x = read_calibrated(ch, g, n)", {"read_calibrated"})
    assert calls == [("read_calibrated", "(<expr>, <expr>, <expr>)")]


def test_keyword_arguments_are_captured():
    calls = extract_skill_calls("read_calibrated(1, gain=8, n=512)", {"read_calibrated"})
    assert calls == [("read_calibrated", "(1, gain=8, n=512)")]


def test_distinct_args_counts_unique_tuples():
    stats = SkillStats(arg_tuples=["(1, 8, 512)", "(1, 8, 512)", "(2, 4, 64)"])
    assert stats.distinct_args == 2


def test_malformed_source_does_not_raise():
    assert extract_skill_calls("def solve(:\n  bad", {"x"}) == []


def test_utility_is_the_success_share():
    assert SkillStats(solved_with=3, failed_with=1).utility == 0.75
    assert SkillStats().utility == 0.0


# --------------------------------------------------------------- the store

def test_skills_survive_the_disk_round_trip(tmp_path, store):
    reloaded = SkillStore(tmp_path / "lib")
    assert [s.name for s in reloaded.all()] == ["band_power_uv", "read_calibrated"]
    assert reloaded.get("read_calibrated").source == READ
    assert reloaded.get("band_power_uv").calls == ("read_calibrated",)
    assert reloaded.composition_depth() == 2


def test_readding_a_name_bumps_the_version_and_keeps_stats(store):
    store.get("read_calibrated").stats.called = 7
    store.update(store.get("read_calibrated"))
    store.add(make("read_calibrated", READ + "    # revised\n", "improved reader"))
    skill = store.get("read_calibrated")
    assert skill.version == 2 and skill.stats.called == 7


def test_render_emits_dependencies_before_their_callers(store):
    text = store.render([store.get("band_power_uv")])
    assert text.index("def read_calibrated") < text.index("def band_power_uv")


def test_render_of_a_leaf_skill_is_just_that_skill(store):
    assert store.render([store.get("read_calibrated")]).count("def ") == 1


def test_deprecated_skills_are_hidden_but_kept(store, tmp_path):
    skill = store.get("band_power_uv")
    skill.deprecated = True
    skill.deprecation_reason = "superseded"
    store.update(skill)

    reloaded = SkillStore(tmp_path / "lib")
    assert [s.name for s in reloaded.all()] == ["read_calibrated"]
    assert len(reloaded) == 2
    assert reloaded.get("band_power_uv").deprecated


def test_index_json_is_written(store):
    import json
    index = json.loads((store.root / "index.json").read_text())
    assert index["n_skills"] == 2 and index["call_graph_depth"] == 2
    assert {s["name"] for s in index["skills"]} == {"read_calibrated", "band_power_uv"}


def test_snapshot_freezes_the_library(store, tmp_path):
    frozen = store.snapshot(tmp_path / "frozen")
    store.add(make("extra", "def extra():\n    return 1\n", "another"))
    assert len(SkillStore(frozen).all()) == 2
    assert len(store.all()) == 3


def test_stats_report_never_called_skills(store):
    assert set(store.stats()["never_called"]) == {"read_calibrated", "band_power_uv"}


# ------------------------------------------------------------- retrieval

def test_lexical_retriever_ranks_the_relevant_skill_first(store):
    query = "Report band_power(x, 8.0, 12.0) in microvolts squared for channel 3."
    ranked = LexicalRetriever().rank(query, store.all())
    assert ranked[0][0].name == "band_power_uv"


def test_top_k_limits_and_filters(store):
    query = "band power in a frequency band"
    assert len(top_k(LexicalRetriever(), query, store.all(), k=1)) == 1
    assert top_k(LexicalRetriever(), "zzzz", store.all(), k=5, min_score=1e9) == []


def test_retrieval_on_an_empty_library_is_empty():
    assert LexicalRetriever().rank("anything", []) == []


def test_a_locally_redefined_skill_does_not_count_as_reuse():
    """An agent that rewrites a skill from scratch has reused nothing. Counting
    it inflates the reuse rate with exactly the behaviour the library exists to
    replace. Caught when the reference backend, which never touches the library,
    reported six calls to read_calibrated."""
    source = (
        "def read_calibrated(ch, gain, n):\n"
        "    return 1.0\n"
        "def solve(rig):\n"
        "    return read_calibrated(1, 8, 512)\n"
    )
    assert extract_skill_calls(source, {"read_calibrated"}) == []


def test_a_genuinely_called_skill_still_counts():
    source = "def solve(rig):\n    return read_calibrated(1, 8, 512)\n"
    assert extract_skill_calls(source, {"read_calibrated"}) == [
        ("read_calibrated", "(1, 8, 512)")]


def test_shadowing_one_skill_does_not_hide_another():
    source = (
        "def read_calibrated(ch, gain, n):\n"
        "    return 1.0\n"
        "def solve(rig):\n"
        "    return band_power_uv(read_calibrated(1, 8, 512), 8.0, 12.0)\n"
    )
    assert extract_skill_calls(source, {"read_calibrated", "band_power_uv"}) == [
        ("band_power_uv", "(<expr>, 8.0, 12.0)")]


# ------------------------------------------------- trivial wrapper rejection

WRAPPERS = {
    "arm_rig": 'def arm_rig(rig):\n    """Arm the rig."""\n    rig.arm()\n',
    "set_gain": 'def set_gain(rig, ch, g):\n    """Set gain."""\n    rig.set_gain(ch, g)\n',
    "sample_data": 'def sample_data(rig, ch, n):\n    """Sample."""\n    return rig.sample(ch, n)\n',
}

REAL = {
    "calculate_rms": (
        'def calculate_rms(data):\n'
        '    """RMS of the data."""\n'
        '    return np.sqrt(np.mean(np.array(data) ** 2))\n'),
    "apply_calibration": (
        'def apply_calibration(rig, ch, data):\n'
        '    """Convert to microvolts."""\n'
        '    k = rig.cal_const(ch)\n'
        '    return [x * k for x in data]\n'),
    "read_calibrated": (
        'def read_calibrated(ch, gain, n):\n'
        '    """Read in microvolts."""\n'
        '    rig.set_gain(ch, gain)\n'
        '    rig.settle()\n'
        '    rig.arm()\n'
        '    raw = np.asarray(rig.sample(ch, n), dtype=float)\n'
        '    return raw * rig.cal_const(ch) / gain\n'),
}


@pytest.mark.parametrize("name", sorted(WRAPPERS))
def test_pass_through_wrappers_are_detected(name):
    """These six were admitted in a smoke run and frozen-probe success fell
    from 83% to 0%: offered a set_gain wrapper on an easy task that never
    needed a gain change, the model called it, and rule 2 silently disarmed
    the front-end."""
    from eda.library.skill import is_trivial_wrapper
    assert is_trivial_wrapper(WRAPPERS[name], name)


@pytest.mark.parametrize("name", sorted(REAL))
def test_real_helpers_are_not_mistaken_for_wrappers(name):
    from eda.library.skill import is_trivial_wrapper
    assert not is_trivial_wrapper(REAL[name], name)


def test_a_wrapper_with_a_computed_argument_is_not_trivial():
    from eda.library.skill import is_trivial_wrapper
    src = 'def f(rig, ch, n):\n    return rig.sample(ch, n * 2)\n'
    assert not is_trivial_wrapper(src, "f")
