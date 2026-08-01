"""Tests for the analysis layer, which produces every reported number."""

import json

import numpy as np
import pytest

from eda import analysis as A


def write_probe(root, label, rows):
    d = root / label
    d.mkdir(parents=True, exist_ok=True)
    (d / "trajectories.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n")


def task_row(task_id, solved, steps=3, tokens=1000, memory_tokens=0):
    return {"task_id": task_id, "solved": solved, "steps": steps,
            "prompt_tokens": tokens, "completion_tokens": 0,
            "memory_tokens": memory_tokens, "tier": "medium",
            "family": "rms_uv"}


# --------------------------------------------------------- paired bootstrap

def test_a_consistent_difference_is_detected():
    a = np.ones(30)
    b = np.zeros(30)
    out = A.paired_bootstrap(a, b)
    assert out["diff"] == 1.0 and out["significant"]
    assert out["lo"] > 0


def test_no_difference_is_not_called_significant():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    out = A.paired_bootstrap(x, x.copy())
    assert out["diff"] == pytest.approx(0.0, abs=1e-9)
    assert not out["significant"]


def test_pairing_detects_a_small_shift_that_is_swamped_unpaired():
    """The reason comparisons here are paired: a consistent per-task gain is
    detectable even when between-task variance is far larger than the effect."""
    rng = np.random.default_rng(1)
    difficulty = rng.normal(scale=10.0, size=60)     # some tasks are just harder
    a = difficulty + 0.5
    b = difficulty
    assert A.paired_bootstrap(a, b)["significant"]


def test_empty_input_is_handled():
    out = A.paired_bootstrap(np.array([]), np.array([]))
    assert out["n"] == 0 and out["diff"] is None and not out["significant"]


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="paired arrays must match"):
        A.paired_bootstrap(np.zeros(3), np.zeros(4))


def test_bootstrap_is_deterministic_given_a_seed():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=40), rng.normal(size=40)
    assert A.paired_bootstrap(a, b, seed=7) == A.paired_bootstrap(a, b, seed=7)


# ------------------------------------------------------------- comparison

def test_steps_are_compared_only_on_tasks_both_arms_solved(tmp_path):
    """Dropping failures from one side only makes the weaker method look
    faster, because the tasks it still solves are the easy ones."""
    good, bad = tmp_path / "good", tmp_path / "bad"
    write_probe(good, "probe-after-050", [
        task_row("t1", True, steps=2), task_row("t2", True, steps=2),
        task_row("t3", True, steps=6)])
    write_probe(bad, "probe-after-050", [
        task_row("t1", True, steps=4), task_row("t2", True, steps=4),
        task_row("t3", False, steps=6)])

    out = A.compare(good, bad, 50)
    assert out["n_shared"] == 3
    assert out["success_rate"]["diff"] == pytest.approx(1 / 3)
    # Only t1 and t2 count: 2 vs 4 steps.
    assert out["steps_on_tasks_both_solved"]["n"] == 2
    assert out["steps_on_tasks_both_solved"]["diff"] == pytest.approx(-2.0)


def test_compare_reports_when_there_is_nothing_shared(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_probe(a, "probe-after-050", [task_row("x", True)])
    write_probe(b, "probe-after-050", [task_row("y", True)])
    assert A.compare(a, b, 50)["n"] == 0


def test_missing_checkpoint_yields_no_outcomes(tmp_path):
    assert A.probe_outcomes(tmp_path, 999) == {}


# ------------------------------------------------------- negative transfer

def test_negative_transfer_finds_tasks_memory_made_worse(tmp_path):
    """A library that lifts the mean can still be making specific tasks worse.
    Only a paired per-task view shows it."""
    with_mem, without = tmp_path / "with", tmp_path / "without"
    write_probe(with_mem, "probe-after-050", [
        task_row("t1", True), task_row("t2", False), task_row("t3", True)])
    write_probe(without, "probe-after-050", [
        task_row("t1", False), task_row("t2", True), task_row("t3", True)])

    out = A.negative_transfer(with_mem, without, 50)
    assert out["hurt"] == ["t2"] and out["helped"] == ["t1"]
    assert out["net"] == 0


# ------------------------------------------------------------- aggregation

def test_curves_are_averaged_across_orderings():
    runs = [
        {"arm": "skills", "curve": {"points": [
            {"after_tasks": 0, "probe_success": 0.2, "n_skills": 0},
            {"after_tasks": 50, "probe_success": 0.6, "n_skills": 9}]}},
        {"arm": "skills", "curve": {"points": [
            {"after_tasks": 0, "probe_success": 0.4, "n_skills": 0},
            {"after_tasks": 50, "probe_success": 0.8, "n_skills": 11}]}},
    ]
    out = A.aggregate_curves(runs)["skills"]
    assert out["n_orderings"] == 2
    assert out["points"][0]["mean_success"] == pytest.approx(0.3)
    assert out["points"][1]["mean_success"] == pytest.approx(0.7)
    assert out["points"][1]["mean_skills"] == pytest.approx(10.0)
    assert out["points"][1]["sd_success"] > 0


# ------------------------------------------------------ memorization audit

class _Stats:
    def __init__(self, called=0, distinct=0, retrieved=0, solved=0, failed=0):
        self.called, self.retrieved = called, retrieved
        self.solved_with, self.failed_with = solved, failed
        self._distinct = distinct

    @property
    def distinct_args(self):
        return self._distinct

    @property
    def utility(self):
        total = self.solved_with + self.failed_with
        return self.solved_with / total if total else 0.0


class _Skill:
    def __init__(self, name, stats):
        self.name, self.stats = name, stats
        self.params, self.origin_task = ("ch", "n"), "stream-001"

    @property
    def signature(self):
        return f"{self.name}(ch, n)"


class _Store:
    def __init__(self, skills):
        self._skills = skills

    def all(self, include_deprecated=False):
        return self._skills

    def composition_depth(self):
        return 2


def test_a_skill_reused_with_one_argument_tuple_is_flagged_memorized():
    store = _Store([
        _Skill("cached", _Stats(called=5, distinct=1, solved=5)),
        _Skill("real", _Stats(called=5, distinct=4, solved=4, failed=1)),
        _Skill("unused", _Stats()),
    ])
    report = A.memorization_report(store)
    assert report["n_memorized"] == 1
    assert report["n_never_called"] == 1
    assert [r["name"] for r in report["skills"] if r["memorized"]] == ["cached"]


def test_empty_library_reports_cleanly():
    assert A.memorization_report(_Store([]))["n_skills"] == 0


def test_retrieval_report_separates_retrieval_from_reasoning(tmp_path):
    write_probe(tmp_path, "probe-after-050", [
        task_row("t1", True, memory_tokens=300),
        task_row("t2", False, memory_tokens=300),
        task_row("t3", True, memory_tokens=0)])
    out = A.retrieval_report(tmp_path, 50)
    assert out["n_with_retrieval"] == 2
    assert out["solved_with_retrieval"] == 1
    assert out["solved_without_retrieval"] == 1


def test_discover_runs_on_a_missing_directory_is_empty(tmp_path):
    """The report CLI is routinely pointed at a runs directory that does not
    exist yet; it must say so rather than raise."""
    assert A.discover_runs(tmp_path / "nope") == []
