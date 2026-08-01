"""The Phase 5 experiment: 50 sequential tasks, measured on a frozen probe set.

This module implements the frozen-probe contract from ROADMAP.md, which is the
single decision the whole project rests on.

The learning curve is **never** read off the task stream. It is measured on a
probe set that is identical at every checkpoint, with the library frozen and no
writes permitted. Reading the curve off the stream itself confounds library
growth with task order: if tasks 40-50 happen to be easier, or happen to
resemble each other, the curve rises for reasons that have nothing to do with
learning. Holding the probe set fixed makes the x-axis "how much experience"
and holds everything else still.

Freezing is enforced in three places at once, because any one of them alone
would leak:

  - the memory's `frozen` flag stops writes, stat updates and abstraction;
  - the library directory is snapshotted before each probe, so a leak would be
    detectable after the fact by diffing;
  - the probe's ledger is scoped separately, so probe compute is never charged
    to the stream and cannot flatter the cost accounting.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import runner
from .agents.coder import CoderAgent
from .agents.memory import NoMemory, RecallMemory, SkillMemory
from .backends.mock import LedgeredBackend
from .envs import tasks as T
from .ledger import CallLedger
from .library.retrieve import build_retriever
from .library.store import SkillStore

DEFAULT_CHECKPOINTS = (0, 10, 20, 30, 40, 50)


@dataclass
class CheckpointRecord:
    after_tasks: int
    probe: dict
    library: dict
    stream_so_far: dict
    wall_s: float


def build_memory(arm: str, *, store_root: Path, retriever, backend,
                 budget_tokens: int, k: int, timeout_s: float):
    """Construct the memory strategy for an arm. The only thing arms differ by."""
    if arm == "no-memory":
        return NoMemory()
    if arm == "recall":
        return RecallMemory(retriever=retriever, budget_tokens=budget_tokens, k=k)
    if arm == "skills":
        return SkillMemory(SkillStore(store_root), retriever, backend, k=k,
                           timeout_s=timeout_s)
    # `skills-no-curation` is deliberately absent until Phase 4 lands. An arm
    # whose distinguishing flag nothing reads would run, produce numbers, and be
    # indistinguishable from `skills` -- a silently inert control is worse than
    # a missing one.
    if arm == "oracle-skills":
        # backend=None means retrieval-only: the hand-written library is held
        # constant from task 0. That is the point of the ceiling arm.
        store = SkillStore(store_root)
        _seed_oracle(store)
        return SkillMemory(store, retriever, None, k=k, timeout_s=timeout_s)
    raise ValueError(f"unknown arm {arm!r}")


def _seed_oracle(store: SkillStore) -> None:
    """Install the reference procedures as a pre-built library."""
    from .library.oracle_lib import ORACLE_SKILLS

    for skill in ORACLE_SKILLS():
        store.add(skill)


def evaluate_frozen(agent, memory, probe_tasks, out_dir: Path, label: str) -> dict:
    """Run the probe set with the library read-only.

    Restores the previous frozen state rather than assuming it was False, so a
    caller that is already frozen is not silently unfrozen by a probe.
    """
    previous = memory.frozen
    memory.frozen = True
    try:
        results = runner.run_tasks(agent, probe_tasks, out_dir=out_dir / label,
                                   meta={"phase": "frozen-probe", "label": label},
                                   log=lambda *_: None)
    finally:
        memory.frozen = previous
    return runner.summarize(results)


def run_arm(
    arm: str,
    order_seed: int,
    backend,
    out_dir: str | Path,
    *,
    checkpoints=DEFAULT_CHECKPOINTS,
    max_steps: int = 6,
    timeout_s: float = 25.0,
    k: int = 4,
    budget_tokens: int = 1200,
    retriever_kind: str = "embedding",
    probe_split: str = "probe",
    stream_limit: int = 0,
    probe_limit: int = 0,
    log=print,
) -> dict:
    """Run one (arm, ordering) cell of the experiment."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stream = T.stream_order(order_seed)
    probe_tasks = T.generate(probe_split)
    if stream_limit:
        stream = stream[:stream_limit]
    if probe_limit:
        probe_tasks = probe_tasks[:probe_limit]

    ledger = CallLedger()
    wrapped = LedgeredBackend(backend, ledger)
    retriever = build_retriever(retriever_kind)

    memory = build_memory(arm, store_root=out_dir / "library", retriever=retriever,
                          backend=wrapped, budget_tokens=budget_tokens, k=k,
                          timeout_s=timeout_s)
    agent = CoderAgent(wrapped, max_steps=max_steps, timeout_s=timeout_s,
                       memory=memory)

    records: list[CheckpointRecord] = []
    stream_results: list = []
    started = time.time()
    checkpoints = sorted(set(checkpoints))

    stream_log = (out_dir / "stream.jsonl").open("w")
    try:
        for i in range(len(stream) + 1):
            if i in checkpoints:
                label = f"probe-after-{i:03d}"
                ledger.scope(label)
                snapshot = _snapshot(memory, out_dir / "snapshots" / label)
                probe_summary = evaluate_frozen(agent, memory, probe_tasks,
                                                out_dir, label)
                record = CheckpointRecord(
                    after_tasks=i,
                    probe=probe_summary,
                    library=dict(memory.stats(), **snapshot),
                    stream_so_far=runner.summarize(stream_results)["overall"],
                    wall_s=round(time.time() - started, 1),
                )
                records.append(record)
                log(f"  [checkpoint {i:3d}] probe success="
                    f"{probe_summary['overall']['success_rate']:6.1%}  "
                    f"steps@success={probe_summary['overall']['mean_steps_on_success']}  "
                    f"library={memory.stats().get('n_skills', 0)}")
                _write_curve(out_dir, arm, order_seed, records)

            if i == len(stream):
                break

            task = stream[i]
            ledger.scope(f"stream/{task.task_id}")
            result = agent.solve(task)
            stream_results.append(result)
            stream_log.write(json.dumps(result.to_json()) + "\n")
            stream_log.flush()
            log(f"[{i + 1:3d}/{len(stream)}] {task.task_id} {task.tier:6s} "
                f"{task.family:26s} {'PASS' if result.solved else 'fail'} "
                f"steps={result.steps}")
    finally:
        stream_log.close()

    summary = {
        "arm": arm, "order_seed": order_seed,
        "checkpoints": [asdict(r) for r in records],
        "stream": runner.summarize(stream_results),
        "memory": memory.stats(),
        "ledger": ledger.totals(),
        "ledger_by_tag": _ledger_split(ledger),
        "wall_s": round(time.time() - started, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _snapshot(memory, dest: Path) -> dict:
    store = getattr(memory, "store", None)
    if store is None:
        return {}
    store.snapshot(dest)
    return {"snapshot": str(dest)}


def _ledger_split(ledger: CallLedger) -> dict:
    """Separate probe compute from stream compute.

    Probe evaluation costs real tokens. Folding them into the stream total
    would make a method look more expensive the more often it was measured,
    which is an artefact of the protocol rather than of the method.
    """
    stream = {"llm_calls": 0, "total_tokens": 0}
    probe = {"llm_calls": 0, "total_tokens": 0}
    for call in ledger.calls:
        bucket = stream if call.tag.startswith("stream/") else probe
        bucket["llm_calls"] += 1
        bucket["total_tokens"] += call.total_tokens
    return {"stream": stream, "probe": probe}


def _write_curve(out_dir: Path, arm: str, seed: int, records) -> None:
    """The headline curve, written incrementally so a killed run is still usable."""
    (out_dir / "curve.json").write_text(json.dumps({
        "arm": arm,
        "order_seed": seed,
        "points": [
            {
                "after_tasks": r.after_tasks,
                "probe_success": r.probe["overall"]["success_rate"],
                "probe_steps_on_success": r.probe["overall"]["mean_steps_on_success"],
                "probe_success_by_tier": {
                    t: b["success_rate"] for t, b in r.probe["by_tier"].items()
                },
                "n_skills": r.library.get("n_skills", 0),
                "composition_depth": r.library.get("composition_depth", 0),
                "mean_distinct_args": r.library.get("mean_distinct_args", 0),
            }
            for r in records
        ],
    }, indent=2))
