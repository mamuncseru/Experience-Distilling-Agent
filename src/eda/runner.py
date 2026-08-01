"""Task loop, trajectory logging, and summary statistics."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path


def run_tasks(agent, tasks, out_dir: Path | None = None, meta: dict | None = None,
              log=print) -> list:
    """Run `agent` over `tasks`, logging one JSONL record per task."""
    results = []
    handle = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "meta.json").write_text(json.dumps(meta or {}, indent=2))
        handle = (out_dir / "trajectories.jsonl").open("w")

    try:
        for i, task in enumerate(tasks, 1):
            started = time.time()
            result = agent.solve(task)
            results.append(result)
            if handle:
                handle.write(json.dumps(result.to_json()) + "\n")
                handle.flush()
            log(
                f"[{i:3d}/{len(tasks)}] {task.task_id} {task.tier:6s} "
                f"{task.family:26s} {'PASS' if result.solved else 'fail'} "
                f"steps={result.steps} rig={result.rig_calls:3d} "
                f"{time.time() - started:5.1f}s"
            )
    finally:
        if handle:
            handle.close()

    if out_dir is not None:
        (out_dir / "summary.json").write_text(json.dumps(summarize(results), indent=2))
    return results


def summarize(results) -> dict:
    """Success rate and cost, overall and per tier.

    Steps are averaged over *successes only* -- an unsolved task always burns
    the full budget, so including failures makes a method that fails more look
    like one that finishes faster. The success rate is reported alongside for
    exactly that reason.
    """
    def block(rows):
        if not rows:
            return {"n": 0}
        wins = [r for r in rows if r.solved]
        return {
            "n": len(rows),
            "solved": len(wins),
            "success_rate": round(len(wins) / len(rows), 4),
            "mean_steps_on_success": round(
                sum(r.steps for r in wins) / len(wins), 3) if wins else None,
            "mean_llm_calls": round(sum(r.llm_calls for r in rows) / len(rows), 3),
            "mean_total_tokens": round(
                sum(r.prompt_tokens + r.completion_tokens for r in rows) / len(rows), 1),
            "mean_memory_tokens": round(
                sum(r.memory_tokens for r in rows) / len(rows), 1),
            "mean_rig_calls": round(sum(r.rig_calls for r in rows) / len(rows), 2),
            "wall_s": round(sum(r.wall_s for r in rows), 1),
        }

    by_tier = defaultdict(list)
    by_family = defaultdict(list)
    for r in results:
        by_tier[r.tier].append(r)
        by_family[r.family].append(r)

    return {
        "overall": block(results),
        "by_tier": {t: block(rows) for t, rows in sorted(by_tier.items())},
        "by_family": {f: block(rows) for f, rows in sorted(by_family.items())},
    }


def format_summary(summary: dict) -> str:
    lines = []
    o = summary["overall"]
    lines.append(
        f"overall   n={o['n']:3d}  success={o['success_rate']:6.1%}  "
        f"steps@success={o['mean_steps_on_success']}  "
        f"tokens/task={o['mean_total_tokens']:.0f}"
    )
    from .envs.tasks import TIER_ORDER
    for tier in TIER_ORDER:
        b = summary["by_tier"].get(tier)
        if not b or not b["n"]:
            continue
        lines.append(
            f"  {tier:8s} n={b['n']:3d}  success={b['success_rate']:6.1%}  "
            f"steps@success={b['mean_steps_on_success']}"
        )
    return "\n".join(lines)
