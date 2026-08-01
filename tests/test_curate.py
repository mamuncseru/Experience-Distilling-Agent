"""Tests for library curation."""

import pytest

from eda.library.curate import CurationPolicy, curate, find_duplicate, fingerprint
from eda.library.skill import Skill, analyze
from eda.library.store import SkillStore

A = '''\
def alpha(ch, n):
    """Read a channel."""
    total = 0.0
    for i in range(n):
        total += ch
    return total
'''

# Same behaviour as A: different names, different formatting, different docstring.
A_RENAMED = '''\
def beta(channel, count):
    """A completely different sentence about reading."""
    acc = 0.0
    for idx in range(count):
        acc += channel
    return acc
'''

B = '''\
def gamma(ch, n):
    """Something else entirely."""
    return ch * n
'''


def make(name, source, **kw):
    params, calls = analyze(source, name, known=kw.pop("known", set()))
    return Skill(name=name, source=source, description=kw.pop("description", "d"),
                 params=params, calls=calls, origin_task="t", **kw)


@pytest.fixture
def store(tmp_path):
    return SkillStore(tmp_path / "lib")


# ------------------------------------------------------------ fingerprinting

def test_renaming_and_reformatting_do_not_change_the_fingerprint():
    """Source-text comparison would miss nearly every real duplicate -- the
    model rarely reproduces its own naming or formatting exactly."""
    assert fingerprint(make("alpha", A)) == fingerprint(make("beta", A_RENAMED))


def test_different_behaviour_gets_a_different_fingerprint():
    assert fingerprint(make("alpha", A)) != fingerprint(make("gamma", B))


def test_unparseable_source_has_no_fingerprint():
    assert fingerprint(Skill(name="x", source="def (:", description="")) is None


def test_find_duplicate(store):
    store.add(make("alpha", A))
    assert find_duplicate(make("beta", A_RENAMED), store).name == "alpha"
    assert find_duplicate(make("gamma", B), store) is None


# ---------------------------------------------------------------- dedup

def test_duplicates_are_deprecated_not_deleted(store):
    store.add(make("alpha", A))
    store.add(make("beta", A_RENAMED))
    actions = curate(store, CurationPolicy())

    assert len(actions["deduplicated"]) == 1
    assert len(store.all()) == 1
    assert len(store) == 2, "the loser is kept on disk, just hidden"


def test_dedup_keeps_the_more_useful_twin(store):
    store.add(make("alpha", A))
    proven = store.get("alpha")
    proven.stats.called = 5
    store.update(proven)
    store.add(make("beta", A_RENAMED))

    curate(store, CurationPolicy())
    assert [s.name for s in store.all()] == ["alpha"]


# ----------------------------------------------------------- deprecation

def test_a_skill_that_keeps_failing_is_deprecated(store):
    store.add(make("gamma", B))
    bad = store.get("gamma")
    bad.stats.solved_with, bad.stats.failed_with = 0, 4
    store.update(bad)

    actions = curate(store, CurationPolicy())
    assert [a["name"] for a in actions["deprecated"]] == ["gamma"]
    assert store.all() == []


def test_a_skill_is_not_judged_before_it_has_been_used_enough(store):
    store.add(make("gamma", B))
    bad = store.get("gamma")
    bad.stats.failed_with = 1
    store.update(bad)

    assert curate(store, CurationPolicy())["deprecated"] == []
    assert len(store.all()) == 1


def test_a_useful_skill_survives(store):
    store.add(make("gamma", B))
    good = store.get("gamma")
    good.stats.solved_with, good.stats.failed_with = 4, 1
    store.update(good)

    assert curate(store, CurationPolicy())["deprecated"] == []


# ------------------------------------------------------ dependency safety

def test_a_dependency_is_never_retired(store):
    """Removing a skill an active skill calls turns a library entry into a
    NameError at retrieval time, which costs an attempt and reads as a
    reasoning failure."""
    store.add(make("gamma", B))
    caller = '''\
def delta(ch, n):
    """Uses gamma."""
    return gamma(ch, n) * 2
'''
    store.add(make("delta", caller, known={"gamma"}))

    doomed = store.get("gamma")
    doomed.stats.solved_with, doomed.stats.failed_with = 0, 9
    store.update(doomed)

    curate(store, CurationPolicy())
    assert "gamma" in [s.name for s in store.all()], "a depended-on skill was retired"


# ---------------------------------------------------------- size bounding

def test_growth_is_bounded(store):
    for i in range(8):
        store.add(make(f"s{i}", B.replace("gamma", f"s{i}").replace("* n", f"* n + {i}")))
    curate(store, CurationPolicy(max_skills=5))
    assert len(store.all()) == 5


def test_eviction_prefers_never_called_skills(store):
    for i in range(4):
        store.add(make(f"s{i}", B.replace("gamma", f"s{i}").replace("* n", f"* n + {i}")))
    kept = store.get("s0")
    kept.stats.called, kept.stats.solved_with = 3, 3
    store.update(kept)

    curate(store, CurationPolicy(max_skills=2))
    assert "s0" in [s.name for s in store.all()]


# ----------------------------------------------------------- the ablation

def test_curation_off_admits_everything_and_forgets_nothing(store):
    store.add(make("alpha", A))
    store.add(make("beta", A_RENAMED))
    useless = store.get("beta")
    useless.stats.failed_with = 20
    store.update(useless)

    actions = curate(store, CurationPolicy.off())
    assert actions == {"deduplicated": [], "deprecated": [], "evicted": []}
    assert len(store.all()) == 2


def test_the_two_skill_arms_differ_in_policy(tmp_path):
    from eda import experiment as E
    from eda.library.retrieve import LexicalRetriever

    kw = dict(retriever=LexicalRetriever(), backend=None, budget_tokens=100,
              k=2, timeout_s=5)
    curated = E.build_memory("skills", store_root=tmp_path / "a", **kw)
    raw = E.build_memory("skills-no-curation", store_root=tmp_path / "b", **kw)
    assert curated.policy.dedup and not raw.policy.dedup
    assert raw.policy.max_skills > curated.policy.max_skills
