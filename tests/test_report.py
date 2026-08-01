"""Tests for report generation, focused on the null-result branches.

A report that can only describe success is not a report. These pin that the
findings come out negative when the numbers are negative, and that they name
the right cause -- in particular that a failing oracle arm is reported as "the
premise does not hold here" rather than "our abstraction is bad", since those
are indistinguishable in a flat learned curve.
"""

import json

import pytest

from eda import report as R


def make_run(root, arm, seed, points, probe_rows, checkpoint=50):
    d = root / f"{arm}-s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({"arm": arm, "order_seed": seed}))
    (d / "curve.json").write_text(json.dumps(
        {"arm": arm, "order_seed": seed, "points": points}))
    p = d / f"probe-after-{checkpoint:03d}"
    p.mkdir(exist_ok=True)
    (p / "trajectories.jsonl").write_text(
        "\n".join(json.dumps(r) for r in probe_rows) + "\n")
    return d


def rows(solved_flags, steps=3, memory_tokens=0):
    return [{"task_id": f"probe-{i:03d}", "solved": bool(s), "steps": steps,
             "prompt_tokens": 900, "completion_tokens": 100,
             "memory_tokens": memory_tokens, "tier": "units", "family": "rms_uv"}
            for i, s in enumerate(solved_flags)]


def points(success, skills=0, checkpoint=50, by_tier=None):
    return [{"after_tasks": 0, "probe_success": 0.2, "n_skills": 0,
             "composition_depth": 0, "mean_distinct_args": 0,
             "probe_success_by_tier": by_tier or {}},
            {"after_tasks": checkpoint, "probe_success": success,
             "n_skills": skills, "composition_depth": 1,
             "mean_distinct_args": 2, "probe_success_by_tier": by_tier or {}}]


def test_no_runs_produces_an_honest_stub(tmp_path):
    payload = R.collect(tmp_path)
    assert payload["n_runs"] == 0
    assert "No runs" in R.to_markdown(payload) or "no runs" in R.to_markdown(payload)


def test_a_library_that_does_not_help_is_reported_as_not_helping(tmp_path):
    flags = [1, 0, 1, 0, 1, 0, 1, 0]
    make_run(tmp_path, "skills", 1, points(0.5, skills=7), rows(flags))
    make_run(tmp_path, "no-memory", 1, points(0.5), rows(flags))

    text = " ".join(R.findings(R.collect(tmp_path)))
    assert "did not beat the memoryless floor" in text


def test_a_library_that_hurts_is_reported_as_worse(tmp_path):
    make_run(tmp_path, "skills", 1, points(0.0, skills=6), rows([0] * 8))
    make_run(tmp_path, "no-memory", 1, points(1.0), rows([1] * 8))

    found = R.findings(R.collect(tmp_path))
    assert any("worse than having no memory" in f for f in found)


def test_negative_transfer_is_called_out(tmp_path):
    make_run(tmp_path, "skills", 1, points(0.25, skills=6), rows([1, 0, 0, 0]))
    make_run(tmp_path, "no-memory", 1, points(0.75), rows([1, 1, 1, 0]))

    text = " ".join(R.findings(R.collect(tmp_path)))
    assert "actively harmed" in text


def test_a_failing_oracle_blames_the_premise_not_the_abstraction(tmp_path):
    """The distinction the ceiling arm exists to make. A flat learned curve
    cannot tell 'our skills are bad' from 'skills do not pay here'."""
    flags = [1, 0, 1, 0, 1, 0, 1, 0]
    make_run(tmp_path, "skills", 1, points(0.5, skills=5), rows(flags))
    make_run(tmp_path, "no-memory", 1, points(0.5), rows(flags))
    make_run(tmp_path, "oracle-skills", 1, points(0.5, skills=4), rows(flags))

    text = " ".join(R.findings(R.collect(tmp_path)))
    assert "oracle library also failed" in text
    assert "not that the abstraction step produces bad skills" in text


def test_a_working_oracle_clears_the_premise(tmp_path):
    make_run(tmp_path, "no-memory", 1, points(0.0), rows([0] * 8))
    make_run(tmp_path, "oracle-skills", 1, points(1.0, skills=4), rows([1] * 8))

    text = " ".join(R.findings(R.collect(tmp_path)))
    assert "skills *can* pay here" in text


def test_an_empty_library_is_reported_as_a_bootstrap_failure(tmp_path):
    from eda.library.store import SkillStore

    d = make_run(tmp_path, "skills", 1, points(0.2, skills=0), rows([0] * 6))
    SkillStore(d / "library")                       # creates an empty library

    text = " ".join(R.findings(R.collect(tmp_path)))
    assert "stayed empty" in text and "cannot" in text


def test_abstraction_versus_recall_is_reported_at_matched_budget(tmp_path):
    flags = [1, 1, 0, 0, 1, 1, 0, 0]
    make_run(tmp_path, "skills", 1, points(0.5, skills=6), rows(flags, memory_tokens=400))
    make_run(tmp_path, "recall", 1, points(0.5), rows(flags, memory_tokens=400))
    make_run(tmp_path, "no-memory", 1, points(0.5), rows(flags))

    text = " ".join(R.findings(R.collect(tmp_path)))
    assert "Abstraction bought nothing over raw recall" in text


def test_markdown_renders_curves_tiers_and_comparisons(tmp_path):
    by_tier = {"easy": 1.0, "units": 0.5, "medium": 0.0, "hard": 0.0}
    make_run(tmp_path, "skills", 1, points(0.5, skills=7, by_tier=by_tier),
             rows([1, 1, 0, 0]))
    make_run(tmp_path, "no-memory", 1, points(0.25, by_tier=by_tier),
             rows([1, 0, 0, 0]))

    md = R.to_markdown(R.collect(tmp_path))
    assert "## Learning curves" in md
    assert "## Success by tier" in md
    assert "## Paired comparisons" in md
    assert "## Findings" in md
    assert "`skills`" in md and "`no-memory`" in md


def test_write_emits_both_artifacts(tmp_path):
    make_run(tmp_path / "runs", "skills", 1, points(0.5, skills=3), rows([1, 0]))
    out = tmp_path / "out"
    R.write(tmp_path / "runs", out)
    assert (out / "report.md").exists() and (out / "report.json").exists()
    assert json.loads((out / "report.json").read_text())["n_runs"] == 1
