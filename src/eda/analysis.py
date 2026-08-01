"""Curves, confidence intervals, and the memorization audit.

Comparisons here are **paired**. Every arm is evaluated on the same probe tasks
at the same checkpoints, so the right unit of resampling is the task, not the
run: pairing removes the variance from some probe tasks simply being harder
than others, which otherwise swamps the effect being measured. An unpaired
comparison on 30 tasks would need a much larger difference to clear the noise,
and would be the wrong test besides.

Steps-to-completion is only ever averaged over tasks **both** arms solved. A
method that fails more tasks looks faster if failures are dropped from one side
only, because the tasks it still solves are the easy ones.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ loading

def load_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    curve = json.loads((run_dir / "curve.json").read_text())
    return {"dir": str(run_dir), "arm": summary["arm"],
            "order_seed": summary["order_seed"], "summary": summary,
            "curve": curve}


def probe_outcomes(run_dir: str | Path, after_tasks: int) -> dict[str, dict]:
    """Per-task outcomes at one checkpoint, keyed by task id."""
    path = Path(run_dir) / f"probe-after-{after_tasks:03d}" / "trajectories.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["task_id"]: r for r in rows}


def discover_runs(root: str | Path) -> list[dict]:
    root = Path(root)
    if not root.is_dir():
        return []
    runs = []
    for d in sorted(root.iterdir()):
        if (d / "summary.json").exists() and (d / "curve.json").exists():
            runs.append(load_run(d))
    return runs


# --------------------------------------------------------------- statistics

def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000,
                     seed: int = 0, alpha: float = 0.05) -> dict:
    """Bootstrap CI for mean(a) - mean(b) over paired observations."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must match: {a.shape} vs {b.shape}")
    if a.size == 0:
        return {"n": 0, "diff": None, "lo": None, "hi": None, "significant": False}

    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "n": int(diff.size),
        "diff": float(diff.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "significant": bool(lo > 0 or hi < 0),
    }


def compare(run_a: str | Path, run_b: str | Path, after_tasks: int,
            seed: int = 0) -> dict:
    """Paired comparison of two runs at one checkpoint."""
    oa, ob = probe_outcomes(run_a, after_tasks), probe_outcomes(run_b, after_tasks)
    shared = sorted(set(oa) & set(ob))
    if not shared:
        return {"n": 0, "note": "no shared probe tasks"}

    solved = paired_bootstrap(
        np.array([oa[t]["solved"] for t in shared]),
        np.array([ob[t]["solved"] for t in shared]), seed=seed)

    # Steps only over tasks BOTH arms solved.
    both = [t for t in shared if oa[t]["solved"] and ob[t]["solved"]]
    steps = paired_bootstrap(
        np.array([oa[t]["steps"] for t in both]),
        np.array([ob[t]["steps"] for t in both]), seed=seed) if both else {
        "n": 0, "diff": None, "lo": None, "hi": None, "significant": False}

    tokens = paired_bootstrap(
        np.array([oa[t]["prompt_tokens"] + oa[t]["completion_tokens"] for t in shared]),
        np.array([ob[t]["prompt_tokens"] + ob[t]["completion_tokens"] for t in shared]),
        seed=seed)

    return {"n_shared": len(shared), "success_rate": solved,
            "steps_on_tasks_both_solved": steps, "total_tokens": tokens}


def aggregate_curves(runs: list[dict]) -> dict[str, dict]:
    """Mean curve per arm across orderings, with a spread."""
    by_arm = defaultdict(list)
    for run in runs:
        by_arm[run["arm"]].append(run["curve"]["points"])

    out = {}
    for arm, curves in by_arm.items():
        checkpoints = sorted({p["after_tasks"] for c in curves for p in c})
        points = []
        for cp in checkpoints:
            vals = [p["probe_success"] for c in curves for p in c
                    if p["after_tasks"] == cp]
            skills = [p["n_skills"] for c in curves for p in c
                      if p["after_tasks"] == cp]
            points.append({
                "after_tasks": cp,
                "mean_success": float(np.mean(vals)) if vals else None,
                "sd_success": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n_orderings": len(vals),
                "mean_skills": float(np.mean(skills)) if skills else 0.0,
            })
        out[arm] = {"points": points, "n_orderings": len(curves)}
    return out


# ---------------------------------------------------------- memorization audit

def memorization_report(store) -> dict:
    """Is the library abstracting, or caching answers?

    A skill invoked only ever with the arguments it was learned from is a
    memorized answer wearing a signature. Reuse counts -- the number usually
    reported -- cannot distinguish the two, so `distinct_args` is the number
    that matters here.
    """
    skills = store.all()
    if not skills:
        return {"n_skills": 0, "verdict": "empty library"}

    rows = [{
        "name": s.name,
        "signature": s.signature,
        "params": len(s.params),
        "retrieved": s.stats.retrieved,
        "called": s.stats.called,
        "distinct_args": s.stats.distinct_args,
        "utility": round(s.stats.utility, 3),
        "origin_task": s.origin_task,
        "memorized": s.stats.called > 1 and s.stats.distinct_args <= 1,
    } for s in skills]

    reused = [r for r in rows if r["called"] > 0]
    memorized = [r for r in rows if r["memorized"]]
    return {
        "n_skills": len(rows),
        "n_ever_called": len(reused),
        "n_never_called": len(rows) - len(reused),
        "n_memorized": len(memorized),
        "mean_distinct_args": round(
            float(np.mean([r["distinct_args"] for r in reused])), 2) if reused else 0.0,
        "composition_depth": store.composition_depth(),
        "skills": sorted(rows, key=lambda r: -r["called"]),
    }


def retrieval_report(run_dir: str | Path, after_tasks: int) -> dict:
    """Separate retrieval failures from reasoning failures.

    An agent that fails with the right skill in context has a reasoning
    problem; one that fails without it has a retrieval problem. They need
    different fixes and are indistinguishable in the success rate.
    """
    outcomes = probe_outcomes(run_dir, after_tasks)
    if not outcomes:
        return {"n": 0}
    with_memory = [r for r in outcomes.values() if r.get("memory_tokens", 0) > 0]
    return {
        "n": len(outcomes),
        "n_with_retrieval": len(with_memory),
        "solved_with_retrieval": sum(r["solved"] for r in with_memory),
        "solved_without_retrieval": sum(
            r["solved"] for r in outcomes.values() if r.get("memory_tokens", 0) == 0),
        "mean_memory_tokens": round(float(np.mean(
            [r.get("memory_tokens", 0) for r in outcomes.values()])), 1),
    }


def negative_transfer(run_with: str | Path, run_without: str | Path,
                      after_tasks: int) -> dict:
    """Tasks failed *with* memory that the same model passed *without* it.

    The cost nobody reports. A library that lifts the mean can still be making
    specific tasks worse, and only a paired per-task view shows it.
    """
    a, b = probe_outcomes(run_with, after_tasks), probe_outcomes(run_without, after_tasks)
    shared = sorted(set(a) & set(b))
    hurt = [t for t in shared if b[t]["solved"] and not a[t]["solved"]]
    helped = [t for t in shared if a[t]["solved"] and not b[t]["solved"]]
    return {
        "n_shared": len(shared),
        "n_hurt": len(hurt), "hurt": hurt,
        "n_helped": len(helped), "helped": helped,
        "net": len(helped) - len(hurt),
    }
