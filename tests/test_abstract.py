"""Tests for skill admission, abstraction, and the three memory strategies.

The gate that earns its keep is the variant check. A "skill" that returns the
constant its originating task happened to need passes parsing, execution and
its own task -- every gate except the one that asks it to work on an instrument
it has not seen.
"""

import pytest

from eda.agents.coder import CoderAgent
from eda.agents.memory import NoMemory, RecallMemory, SkillMemory
from eda.backends.mock import ScriptedBackend
from eda.envs import tasks as T
from eda.library import abstract as A
from eda.library.retrieve import LexicalRetriever
from eda.library.skill import Skill, analyze
from eda.library.store import SkillStore
from eda.library.verify import verify

READER = '''\
def read_calibrated(ch, gain, n):
    """Return n samples of a channel in microvolts at the given gain."""
    rig.set_gain(ch, gain)
    rig.settle()
    rig.arm()
    raw = np.asarray(rig.sample(ch, n), dtype=float)
    k = rig.cal_const(ch)
    return raw * k / gain
'''


@pytest.fixture(scope="module")
def rms_task():
    return next(t for t in T.generate("dev")
                if t.family == "rms_uv" and t.tier == "hard")


def good_block(task):
    p = task.params
    return READER + (
        f"\n\ndef solve(rig):\n"
        f"    x = read_calibrated({p['ch']}, {p['gain']}, {p['n']})\n"
        f"    return float(np.sqrt(np.mean(x ** 2)))\n"
    )


def memorised_block(task):
    return (
        'def measured_value():\n'
        '    """Return the RMS amplitude of the channel in microvolts."""\n'
        f"    return {task.truth!r}\n\n\n"
        "def solve(rig):\n"
        "    return measured_value()\n"
    )


def fence(text):
    return f"```python\n{text}```"


# --------------------------------------------------------------- admission

def test_a_real_abstraction_is_admitted(rms_task):
    assert verify(good_block(rms_task), rms_task).ok


def test_a_memorised_constant_is_rejected(rms_task):
    """It passes its own task perfectly. That is exactly why the gate exists."""
    admission = verify(memorised_block(rms_task), rms_task)
    assert not admission.ok
    assert "memorised" in admission.reason
    # ...and it really did pass the origin task.
    assert admission.origin_value == pytest.approx(rms_task.truth)


def test_block_without_a_reusable_helper_is_rejected(rms_task):
    block = f"def solve(rig):\n    return {rms_task.truth!r}\n"
    assert "no reusable function" in verify(block, rms_task).reason


def test_block_without_solve_is_rejected(rms_task):
    assert "no solve" in verify(READER, rms_task).reason


def test_syntax_error_is_rejected(rms_task):
    assert "does not parse" in verify("def solve(:\n  x", rms_task).reason


def test_wrong_answer_on_its_own_task_is_rejected(rms_task):
    block = READER + "\n\ndef solve(rig):\n    return 1.0\n"
    assert "wrong answer" in verify(block, rms_task).reason


# -------------------------------------------------------------- abstraction

def test_abstract_admits_and_names_skills(rms_task):
    backend = ScriptedBackend([fence(good_block(rms_task))])
    out = A.abstract(backend, rms_task, "old code", store=None)
    assert out.ok
    assert [s.name for s in out.skills] == ["read_calibrated"]
    skill = out.skills[0]
    assert skill.params == ("ch", "gain", "n")
    assert skill.description.startswith("Return n samples")
    assert skill.origin_task == rms_task.task_id


def test_abstract_rejects_a_memorising_refactor(rms_task):
    backend = ScriptedBackend([fence(memorised_block(rms_task))])
    out = A.abstract(backend, rms_task, "old code", store=None)
    assert not out.ok and out.skills == []


def test_complete_block_resolves_library_references(tmp_path, rms_task):
    """A refactor that *calls* a library skill without redefining it is not
    runnable on its own; admission must resolve it or every good composition
    fails with NameError."""
    store = SkillStore(tmp_path / "lib")
    params, calls = analyze(READER, "read_calibrated")
    store.add(Skill(name="read_calibrated", source=READER, description="reader",
                    params=params, calls=calls))

    p = rms_task.params
    composed = (
        'def rms_uv(ch, gain, n):\n'
        '    """RMS of a channel in microvolts."""\n'
        "    return float(np.sqrt(np.mean(read_calibrated(ch, gain, n) ** 2)))\n\n\n"
        f"def solve(rig):\n    return rms_uv({p['ch']}, {p['gain']}, {p['n']})\n"
    )
    assert not verify(composed, rms_task).ok            # NameError on its own
    assert verify(A.complete_block(composed, store), rms_task).ok


def test_identical_redefinition_is_not_stored_twice(tmp_path, rms_task):
    store = SkillStore(tmp_path / "lib")
    params, calls = analyze(READER, "read_calibrated")
    store.add(Skill(name="read_calibrated", source=READER.strip(),
                    description="reader", params=params, calls=calls))
    backend = ScriptedBackend([fence(good_block(rms_task))])
    out = A.abstract(backend, rms_task, "old", store=store)
    assert [s.name for s in out.skills] == []
    assert "no new reusable function" in out.admission.reason


# ------------------------------------------------------------------ memory

def test_no_memory_carries_nothing(rms_task):
    m = NoMemory()
    assert m.retrieve(rms_task) is None and m.preamble(rms_task) == ""


def test_recall_stores_only_successes(rms_task):
    m = RecallMemory(LexicalRetriever())

    class R:
        def __init__(self, solved):
            self.solved = solved
            self.turns = [type("T", (), {"code": "x = 1"})()]

    m.observe(rms_task, R(False))
    assert m.entries == []
    m.observe(rms_task, R(True))
    assert len(m.entries) == 1
    assert m.retrieve(rms_task).startswith("Solutions you wrote")


def test_recall_respects_its_token_budget(rms_task):
    m = RecallMemory(LexicalRetriever(), budget_tokens=5, k=3)
    m.entries = [(rms_task.prompt, "y = 2\n" * 500)]
    assert m.retrieve(rms_task) is None       # too big for the budget


def test_recall_is_inert_when_frozen(rms_task):
    m = RecallMemory(LexicalRetriever(), frozen=True)
    m.observe(rms_task, type("R", (), {"solved": True,
                                       "turns": [type("T", (), {"code": "x"})()]})())
    assert m.entries == []


def test_skill_memory_puts_retrieved_skills_in_scope(tmp_path, rms_task):
    """The prompt claims retrieved skills are already defined. The preamble is
    what makes that claim true; without it every composed solution NameErrors."""
    store = SkillStore(tmp_path / "lib")
    params, calls = analyze(READER, "read_calibrated")
    store.add(Skill(name="read_calibrated", source=READER, description="reader",
                    params=params, calls=calls))
    mem = SkillMemory(store, LexicalRetriever(), backend=None)

    assert "read_calibrated" in mem.retrieve(rms_task)
    p = rms_task.params
    code = fence(f"def solve(rig):\n"
                 f"    x = read_calibrated({p['ch']}, {p['gain']}, {p['n']})\n"
                 f"    return float(np.sqrt(np.mean(x ** 2)))\n")

    agent = CoderAgent(ScriptedBackend([code]), max_steps=1, memory=mem)
    assert agent.solve(rms_task).solved


def test_skill_memory_records_usage_and_argument_diversity(tmp_path, rms_task):
    store = SkillStore(tmp_path / "lib")
    params, calls = analyze(READER, "read_calibrated")
    store.add(Skill(name="read_calibrated", source=READER, description="reader",
                    params=params, calls=calls))
    mem = SkillMemory(store, LexicalRetriever(), backend=None)
    mem._distil = lambda *a, **k: None            # isolate usage accounting

    p = rms_task.params
    code = fence(f"def solve(rig):\n"
                 f"    x = read_calibrated({p['ch']}, {p['gain']}, {p['n']})\n"
                 f"    return float(np.sqrt(np.mean(x ** 2)))\n")
    CoderAgent(ScriptedBackend([code]), max_steps=1, memory=mem).solve(rms_task)

    skill = SkillStore(tmp_path / "lib").get("read_calibrated")
    assert skill.stats.retrieved == 1 and skill.stats.called == 1
    assert skill.stats.solved_with == 1 and skill.stats.distinct_args == 1


def test_frozen_skill_memory_writes_nothing(tmp_path, rms_task):
    """The frozen-probe contract: probing must not teach the library."""
    store = SkillStore(tmp_path / "lib")
    params, calls = analyze(READER, "read_calibrated")
    store.add(Skill(name="read_calibrated", source=READER, description="reader",
                    params=params, calls=calls))
    mem = SkillMemory(store, LexicalRetriever(), backend=None, frozen=True)

    p = rms_task.params
    code = fence(f"def solve(rig):\n"
                 f"    x = read_calibrated({p['ch']}, {p['gain']}, {p['n']})\n"
                 f"    return float(np.sqrt(np.mean(x ** 2)))\n")
    CoderAgent(ScriptedBackend([code]), max_steps=1, memory=mem).solve(rms_task)

    skill = SkillStore(tmp_path / "lib").get("read_calibrated")
    assert skill.stats.retrieved == 0 and skill.stats.called == 0
    assert len(SkillStore(tmp_path / "lib").all()) == 1
