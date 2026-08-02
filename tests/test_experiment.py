"""Tests for the experiment runner, above all the frozen-probe contract.

If the probe set can teach the library, the checkpoints stop measuring the same
thing at each point and the headline curve is worthless. That failure is
completely silent -- the run finishes, the numbers look better, and nothing
raises. So it is tested from two directions: the memory refuses writes while
frozen, and no skill in a finished run can trace its origin to a probe task.
"""

import json

import pytest

from eda import experiment as E
from eda.agents.coder import TaskResult, Turn
from eda.agents.memory import SkillMemory
from eda.backends.mock import FunctionBackend
from eda.backends.oracle import ReferenceBackend
from eda.envs import tasks as T
from eda.library.oracle_lib import ORACLE_SKILLS
from eda.library.retrieve import LexicalRetriever
from eda.library.store import SkillStore

SKILL_BLOCK = '''```python
def read_channel_uv(ch, n):
    """Read n samples of a channel in microvolts."""
    rig.arm()
    return np.asarray(rig.sample(ch, n), dtype=float)

def solve(rig):
    x = read_channel_uv({ch}, {n})
    return float(np.sqrt(np.mean(x ** 2)))
```'''


@pytest.fixture(scope="module")
def easy_task():
    return [t for t in T.generate("dev")
            if t.tier == "easy" and t.family == "rms_uv"][0]


def solving_backend(task):
    """Solves the task, and refactors on request. Deterministic, no GPU."""
    body = SKILL_BLOCK.format(ch=task.params["ch"], n=task.params["n"])

    def reply(messages, call_index):
        return body
    return FunctionBackend(reply)


# ------------------------------------------------------- the frozen contract

def test_frozen_memory_refuses_to_learn(easy_task, tmp_path):
    store = SkillStore(tmp_path / "lib")
    memory = SkillMemory(store, LexicalRetriever(), solving_backend(easy_task))
    result = TaskResult(task_id=easy_task.task_id, family=easy_task.family,
                        tier=easy_task.tier, split="dev", solved=True, steps=1,
                        turns=[Turn(0, "def solve(rig):\n    return 1.0", "", True, 0, 0.0)])

    memory.frozen = True
    memory.observe(easy_task, result)
    assert len(store) == 0, "a frozen library must not grow"
    assert memory.abstraction_calls == 0, "a frozen library must not even call the model"


def test_frozen_memory_does_not_update_retrieval_stats(easy_task, tmp_path):
    store = SkillStore(tmp_path / "lib")
    for skill in ORACLE_SKILLS():
        store.add(skill)
    memory = SkillMemory(store, LexicalRetriever(), None, frozen=True)

    memory.retrieve(easy_task)
    assert all(s.stats.retrieved == 0 for s in store.all())


def test_offered_entries_do_not_leak_while_frozen(easy_task, tmp_path):
    """`retrieve` fills `_offered` on probe tasks too. Returning early from
    `observe` would leak one entry per probe task per checkpoint."""
    store = SkillStore(tmp_path / "lib")
    for skill in ORACLE_SKILLS():
        store.add(skill)
    memory = SkillMemory(store, LexicalRetriever(), None, frozen=True)

    for _ in range(3):
        memory.retrieve(easy_task)
        memory.observe(easy_task, TaskResult(
            task_id=easy_task.task_id, family="", tier="", split="",
            solved=False, steps=1))
    assert memory._offered == {}


def test_evaluate_frozen_restores_the_previous_state(easy_task, tmp_path):
    store = SkillStore(tmp_path / "lib")
    memory = SkillMemory(store, LexicalRetriever(), None, frozen=True)

    class Agent:
        def solve(self, task):
            return TaskResult(task_id=task.task_id, family=task.family,
                              tier=task.tier, split=task.split, solved=True, steps=1)

    E.evaluate_frozen(Agent(), memory, [easy_task], tmp_path / "out", "probe-0")
    assert memory.frozen is True, "a memory frozen before the probe must stay frozen"


def test_no_skill_in_a_finished_run_came_from_a_probe_task(tmp_path):
    """The end-to-end proof: probe task ids must never appear as skill origins."""
    task = [t for t in T.generate("stream")
            if t.tier == "easy" and t.family == "rms_uv"][0]
    E.run_arm("skills", order_seed=1, backend=solving_backend(task),
              out_dir=tmp_path / "run", checkpoints=(0, 2), max_steps=1,
              stream_limit=2, probe_limit=3, retriever_kind="lexical",
              log=lambda *a: None)

    store = SkillStore(tmp_path / "run" / "library")
    probe_ids = {t.task_id for t in T.generate("probe")}
    origins = {s.origin_task for s in store.all(include_deprecated=True)}
    assert not (origins & probe_ids), f"library learned from probe tasks: {origins & probe_ids}"


# ------------------------------------------------------------- bookkeeping

@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("arm")
    summary = E.run_arm("oracle-skills", order_seed=1, backend=ReferenceBackend(),
                        out_dir=out, checkpoints=(0, 2, 4), max_steps=1,
                        stream_limit=4, probe_limit=3, retriever_kind="lexical",
                        log=lambda *a: None)
    return out, summary


def test_checkpoints_fire_where_requested(run):
    out, _ = run
    points = json.loads((out / "curve.json").read_text())["points"]
    assert [p["after_tasks"] for p in points] == [0, 2, 4]


def test_probe_compute_is_charged_separately_from_the_stream(run):
    _, summary = run
    split = summary["ledger_by_tag"]
    assert split["stream"]["llm_calls"] == 4          # one per stream task
    assert split["probe"]["llm_calls"] == 9           # 3 checkpoints x 3 probe tasks
    assert split["probe"]["total_tokens"] > 0


def test_oracle_library_is_constant_from_task_zero(run):
    out, _ = run
    points = json.loads((out / "curve.json").read_text())["points"]
    assert [p["n_skills"] for p in points] == [4, 4, 4]


def test_a_snapshot_is_written_per_checkpoint(run):
    out, _ = run
    snaps = sorted(p.name for p in (out / "snapshots").iterdir())
    assert snaps == ["probe-after-000", "probe-after-002", "probe-after-004"]
    assert len(SkillStore(out / "snapshots" / "probe-after-000").all()) == 4


def test_stream_trajectories_are_logged(run):
    out, _ = run
    rows = [json.loads(l) for l in (out / "stream.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and all("turns" in r for r in rows)


def test_unknown_arm_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown arm"):
        E.build_memory("wishful", store_root=tmp_path, retriever=LexicalRetriever(),
                       backend=None, budget_tokens=100, k=2, timeout_s=5)


# ------------------------------------------- distil from struggle, not recall

def test_an_easy_tier_success_is_not_distilled(easy_task, tmp_path):
    """The easy tier has no silent rule active, so nothing solved there can
    encode knowledge about the instrument -- only a restatement of its manual.
    That is what poisoned an earlier run: two first-attempt easy successes
    produced six pass-through wrappers and frozen-probe success fell 83% -> 0%."""
    store = SkillStore(tmp_path / "lib")
    memory = SkillMemory(store, LexicalRetriever(), solving_backend(easy_task))
    result = TaskResult(task_id=easy_task.task_id, family=easy_task.family,
                        tier=easy_task.tier, split="dev", solved=True, steps=1,
                        turns=[Turn(0, "def solve(rig):\n    return 1.0", "", True, 0, 0.0)])

    memory.observe(easy_task, result)
    assert memory.abstraction_calls == 0
    assert len(store) == 0


def test_a_first_attempt_units_success_IS_distilled(tmp_path):
    """The case an attempt-count rule wrongly blocked. A units task solved on
    the first try contains the calibrated-read procedure -- exactly what the
    library needs to bootstrap. Measured under the old rule: six stream tasks
    solved, one abstraction call, library empty."""
    units = [t for t in T.generate("dev") if t.tier == "units"][0]
    store = SkillStore(tmp_path / "lib")
    memory = SkillMemory(store, LexicalRetriever(), solving_backend(units))
    result = TaskResult(task_id=units.task_id, family=units.family,
                        tier=units.tier, split="dev", solved=True, steps=1,
                        turns=[Turn(0, "def solve(rig):\n    return 1.0", "", True, 0, 0.0)])

    memory.observe(units, result)
    assert memory.abstraction_calls == 1
