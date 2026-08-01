"""Tests for the sandbox, the agent loop, the ledger and the runner."""

import pytest

from eda import runner, sandbox
from eda.agents.coder import CoderAgent, extract_code
from eda.backends.mock import LedgeredBackend, ScriptedBackend
from eda.backends.oracle import ReferenceBackend
from eda.envs import tasks as T
from eda.ledger import CallLedger


@pytest.fixture(scope="module")
def task():
    return [t for t in T.generate("dev") if t.tier == "hard"][0]


def fence(code):
    return f"```python\n{code}\n```"


# ----------------------------------------------------------------- sandbox

def test_returns_a_value(task):
    r = sandbox.run_code("def solve(rig):\n    return 42.5", task.new_core())
    assert r.ok and r.value == 42.5


def test_counts_instrument_calls(task):
    code = "def solve(rig):\n    rig.arm()\n    rig.status()\n    return 1.0"
    assert sandbox.run_code(code, task.new_core()).rig_calls == 2


@pytest.mark.parametrize("stmt", [
    "import eda",
    "import eda.envs.tasks",
    "import graders",
    "import hidden",
    "import signal_model",
])
def test_project_modules_are_unreachable_from_the_sandbox(task, stmt):
    """The isolation contract. If any of these ever succeeds, the answer key is
    inside the agent's address space and every number becomes suspect."""
    r = sandbox.run_code(f"def solve(rig):\n    {stmt}\n    return 1.0", task.new_core())
    assert not r.ok
    assert "ModuleNotFoundError" in (r.error or "")


def test_timeout_is_enforced(task):
    r = sandbox.run_code("def solve(rig):\n    while True: pass", task.new_core(),
                         timeout_s=3)
    assert r.timed_out and not r.ok and r.wall_s < 15


def test_non_numeric_return_is_reported_not_crashed(task):
    r = sandbox.run_code("def solve(rig):\n    return {'a': 1}", task.new_core())
    assert not r.ok and "not a number" in r.feedback()


def test_missing_solve_is_reported(task):
    r = sandbox.run_code("x = 1", task.new_core())
    assert not r.ok and "solve(rig)" in (r.error or "")


def test_traceback_shows_only_agent_frames(task):
    r = sandbox.run_code("def solve(rig):\n    return 1 / 0", task.new_core())
    assert "<agent>" in r.error and "child.py" not in r.error


def test_stdout_is_captured_and_bounded(task):
    r = sandbox.run_code(
        "def solve(rig):\n    print('x' * 100000)\n    return 1.0", task.new_core())
    assert r.ok and len(r.stdout) <= sandbox.MAX_STDOUT_CHARS + 200
    assert "elided" in r.stdout


# ------------------------------------------------------------- code parsing

def test_extract_code_prefers_the_longest_fenced_block():
    text = "try this:\n```python\nshort\n```\nno, this:\n```\na much longer block\n```"
    assert extract_code(text) == "a much longer block"


def test_extract_code_falls_back_to_raw_text():
    assert extract_code("def solve(rig): return 1.0") == "def solve(rig): return 1.0"


# ------------------------------------------------------------- agent loop

def test_agent_stops_as_soon_as_it_is_correct(task):
    good = fence(f"def solve(rig):\n    return {task.truth!r}")
    backend = ScriptedBackend([good, good, good])
    result = CoderAgent(backend, max_steps=4).solve(task)
    assert result.solved and result.steps == 1 and backend.calls == 1


def test_agent_spends_its_whole_budget_when_wrong(task):
    backend = ScriptedBackend([fence("def solve(rig):\n    return 0.123")])
    result = CoderAgent(backend, max_steps=3).solve(task)
    assert not result.solved and result.steps == 3 and len(result.turns) == 3


def test_agent_retries_and_can_recover(task):
    backend = ScriptedBackend([
        fence("def solve(rig):\n    return 0.1"),
        fence(f"def solve(rig):\n    return {task.truth!r}"),
    ])
    result = CoderAgent(backend, max_steps=4).solve(task)
    assert result.solved and result.steps == 2


def test_failed_attempt_is_replayed_to_the_model(task):
    backend = ScriptedBackend([fence("def solve(rig):\n    return 0.1")])
    CoderAgent(backend, max_steps=2).solve(task)
    last = backend.seen[-1]
    assert last[-2]["role"] == "assistant" and "return 0.1" in last[-2]["content"]
    assert "attempt(s) left" in last[-1]["content"]


def test_each_attempt_gets_a_fresh_instrument(task):
    """Two identical attempts must produce identical readings; if thermal state
    leaked across attempts they would not."""
    code = fence("def solve(rig):\n"
                 "    rig.arm()\n"
                 "    print(rig.sample(1, 256)[:3])\n"
                 "    return 0.0")
    backend = ScriptedBackend([code])
    result = CoderAgent(backend, max_steps=2).solve(task)
    a, b = result.turns[0].observation, result.turns[1].observation
    assert a.split("verdict")[0] == b.split("verdict")[0]


def test_no_memory_agent_reports_zero_memory_tokens(task):
    backend = ScriptedBackend([fence("def solve(rig):\n    return 0.1")])
    assert CoderAgent(backend, max_steps=1).solve(task).memory_tokens == 0


# ---------------------------------------------------------------- ledger

def test_ledger_charges_every_call(task):
    ledger = CallLedger()
    backend = LedgeredBackend(ScriptedBackend([fence("def solve(rig):\n    return 0.1")]),
                              ledger)
    ledger.scope(task.task_id)
    CoderAgent(backend, max_steps=3).solve(task)

    totals = ledger.totals()
    assert totals["llm_calls"] == 3
    assert totals["prompt_tokens"] > 0 and totals["completion_tokens"] > 0
    assert ledger.by_tag()[task.task_id]["llm_calls"] == 3


def test_agent_token_counts_agree_with_the_ledger(task):
    ledger = CallLedger()
    backend = LedgeredBackend(ScriptedBackend([fence("def solve(rig):\n    return 0.1")]),
                              ledger)
    result = CoderAgent(backend, max_steps=2).solve(task)
    assert result.prompt_tokens == ledger.totals()["prompt_tokens"]
    assert result.completion_tokens == ledger.totals()["completion_tokens"]


# ----------------------------------------------------------------- runner

def test_reference_backend_solves_the_whole_dev_split():
    """The harness check: if this is not 100%, no model result is interpretable."""
    agent = CoderAgent(ReferenceBackend(), max_steps=1)
    results = [agent.solve(t) for t in T.generate("dev")]
    summary = runner.summarize(results)
    assert summary["overall"]["success_rate"] == 1.0
    assert summary["overall"]["mean_steps_on_success"] == 1.0


def test_summary_averages_steps_over_successes_only(task):
    class R:
        def __init__(self, solved, steps):
            self.solved, self.steps = solved, steps
            self.tier, self.family = "hard", "rms_uv"
            self.llm_calls = self.rig_calls = self.memory_tokens = 0
            self.prompt_tokens = self.completion_tokens = 0
            self.wall_s = 0.0

    s = runner.summarize([R(True, 2), R(True, 4), R(False, 6)])["overall"]
    assert s["success_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["mean_steps_on_success"] == 3.0


# ------------------------------------------------- feedback matches failure

def test_error_feedback_does_not_blame_the_physics():
    """A NameError must not be reported as 'the value is wrong'. Observed
    sending the model to debug its instrument procedure for six straight
    attempts on a task the easy tier makes trivial."""
    from eda.agents import prompts

    crashed = prompts.observation("error:\nNameError: name 'rms' is not defined",
                                  "the code did not produce a value", False, 3,
                                  produced_value=False)
    assert "did not return a value" in crashed
    assert "the value is wrong" not in crashed
    assert "specifications to implement" in crashed

    wrong = prompts.observation("solve() returned 1.0", "incorrect value", False, 3,
                                produced_value=True)
    assert "the code ran but the value is wrong" in wrong.lower()
    assert "100.0 uV RMS" in wrong


def test_dsp_spec_says_the_definitions_are_not_functions():
    """The spec read as an API listing, so the model called peak_to_peak(x)."""
    from eda.envs.graders import DSP_SPEC

    assert "NOT" in DSP_SPEC and "NameError" in DSP_SPEC


# ------------------------------------------- retries must not be a fixed point

def test_first_attempt_is_greedy_and_retries_are_sampled(task):
    """Under greedy decoding a retry regenerates essentially the same code.
    Observed on the dev probe: a model reproduced a failing attempt
    byte-identically for four more steps, burning its budget exploring nothing.
    The seed argument cannot fix it -- it has no effect when do_sample is False."""
    seen = []

    class Recorder:
        name = "recorder"

        def generate(self, messages, max_new_tokens=900, temperature=0.0, seed=None):
            seen.append(temperature)
            from eda.backends.base import Completion
            return Completion("```python\ndef solve(rig):\n    return 0.1\n```", 1, 1)

    CoderAgent(Recorder(), max_steps=4, temperature=0.0,
               retry_temperature=0.7).solve(task)
    assert seen[0] == 0.0, "the first attempt should be deterministic"
    assert all(t == 0.7 for t in seen[1:]), "retries should be sampled"


def test_explicit_temperature_is_never_lowered_by_the_retry_schedule(task):
    seen = []

    class Recorder:
        name = "recorder"

        def generate(self, messages, max_new_tokens=900, temperature=0.0, seed=None):
            seen.append(temperature)
            from eda.backends.base import Completion
            return Completion("```python\ndef solve(rig):\n    return 0.1\n```", 1, 1)

    CoderAgent(Recorder(), max_steps=3, temperature=0.9,
               retry_temperature=0.7).solve(task)
    assert seen == [0.9, 0.9, 0.9]


def test_contract_forbids_raising_and_demands_a_returned_value():
    from eda.agents import prompts
    contract = prompts.CONTRACT.format(max_steps=6)
    assert "Do not raise" in contract
    assert "ALWAYS return a float" in contract
