"""Command line entry point.

    python -m eda.cli probe --backend hf --split probe
    python -m eda.cli tasks --split stream
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import runner
from .agents.coder import CoderAgent
from .backends.mock import LedgeredBackend
from .envs import tasks as T
from .ledger import CallLedger

REPO = Path(__file__).resolve().parents[2]


def _backend(name: str, model: str):
    if name == "hf":
        from .backends.hf import HFBackend
        return HFBackend(model)
    if name == "reference":
        from .backends.oracle import ReferenceBackend
        return ReferenceBackend()
    raise SystemExit(f"unknown backend {name!r}")


def cmd_probe(args) -> int:
    """The falsification probe: can the model do this with no memory at all?

    If success is already near the ceiling, the environment has no headroom and
    no skill library can demonstrate anything on it. Better to learn that here
    than after building the library.
    """
    tasks = T.generate(args.split)
    if args.limit:
        tasks = tasks[: args.limit]

    ledger = CallLedger()
    backend = LedgeredBackend(_backend(args.backend, args.model), ledger)
    agent = CoderAgent(backend, max_steps=args.max_steps,
                       temperature=args.temperature, timeout_s=args.timeout)

    out_dir = Path(args.out) if args.out else REPO / "runs" / f"probe-{args.split}-{args.backend}"
    meta = {
        "phase": "0f-falsification-probe", "arm": "no-memory",
        "split": args.split, "backend": args.backend, "model": args.model,
        "max_steps": args.max_steps, "temperature": args.temperature,
        "n_tasks": len(tasks),
    }

    print(f"probe: {len(tasks)} tasks from '{args.split}', "
          f"backend={args.backend} model={args.model} max_steps={args.max_steps}\n")
    results = runner.run_tasks(agent, tasks, out_dir=out_dir, meta=meta)

    summary = runner.summarize(results)
    summary["ledger"] = ledger.totals()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n" + runner.format_summary(summary))
    print(f"\nledger: {ledger.totals()}")
    print(f"written to {out_dir}")

    hard = summary["by_tier"].get("hard", {}).get("success_rate")
    if hard is not None and args.backend == "reference":
        # The oracle is a harness check, not an arm: it is *supposed* to score
        # 100%, and reading a headroom verdict off it would be meaningless.
        print(f"\nharness check: hard-tier reference success = {hard:.1%} "
              f"({'OK' if hard == 1.0 else 'BROKEN -- fix before trusting any model run'})")
    elif hard is not None:
        verdict = ("NO HEADROOM -- the environment is too easy; retune the tiers before "
                   "building the library" if hard >= 0.9 else
                   "headroom confirmed -- a skill library has something to buy")
        print(f"\nhard-tier no-memory success = {hard:.1%}: {verdict}")
    return 0


def cmd_tasks(args) -> int:
    for t in T.generate(args.split):
        print(f"{t.task_id}  {t.tier:6s} {t.family:26s} {t.prompt}")
    return 0


ARMS = ("no-memory", "recall", "skills", "skills-no-curation", "oracle-skills")


def cmd_run(args) -> int:
    """Run one (arm, ordering) cell of the Phase 5 experiment."""
    from . import experiment

    out_dir = Path(args.out) if args.out else REPO / "runs" / f"{args.arm}-s{args.seed}"
    backend = _backend(args.backend, args.model)

    print(f"arm={args.arm} order_seed={args.seed} backend={args.backend} "
          f"max_steps={args.max_steps} -> {out_dir}\n")
    summary = experiment.run_arm(
        args.arm, args.seed, backend, out_dir,
        max_steps=args.max_steps, timeout_s=args.timeout, k=args.k,
        budget_tokens=args.budget_tokens, retriever_kind=args.retriever,
        stream_limit=args.stream_limit, probe_limit=args.probe_limit,
        probe_split=args.probe_split,
        checkpoints=(tuple(int(x) for x in args.checkpoints.split(','))
                     if args.checkpoints else experiment.DEFAULT_CHECKPOINTS),
    )

    print("\ncurve (frozen probe at each checkpoint):")
    for point in json.loads((out_dir / "curve.json").read_text())["points"]:
        print(f"  after {point['after_tasks']:3d} tasks  "
              f"success={point['probe_success']:6.1%}  "
              f"steps@success={point['probe_steps_on_success']}  "
              f"skills={point['n_skills']:3d}  depth={point['composition_depth']}")
    print(f"\nstream: {summary['stream']['overall']}")
    print(f"memory: {summary['memory']}")
    print(f"ledger: {summary['ledger_by_tag']}")
    return 0


def cmd_report(args) -> int:
    from . import report

    payload = report.write(args.runs, args.out, final_checkpoint=args.checkpoint)
    print(report.to_markdown(payload))
    print(f"\nwritten to {args.out}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="eda")
    sub = p.add_subparsers(dest="cmd", required=True)

    rn = sub.add_parser("run", help="run one (arm, ordering) cell of the experiment")
    rn.add_argument("--arm", required=True, choices=ARMS)
    rn.add_argument("--seed", type=int, default=1, help="stream ordering seed")
    rn.add_argument("--backend", default="hf", choices=("hf", "reference"))
    rn.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    rn.add_argument("--max-steps", type=int, default=6)
    rn.add_argument("--timeout", type=float, default=25.0)
    rn.add_argument("--k", type=int, default=4, help="skills/trajectories retrieved")
    rn.add_argument("--budget-tokens", type=int, default=1200)
    rn.add_argument("--retriever", default="embedding", choices=("embedding", "lexical"))
    rn.add_argument("--stream-limit", type=int, default=0)
    rn.add_argument("--probe-limit", type=int, default=0)
    rn.add_argument("--probe-split", default="probe",
                    help="split used for the frozen probe evaluation")
    rn.add_argument("--checkpoints", default="",
                    help="comma-separated task counts, e.g. 0,10,20,30,40,50")
    rn.add_argument("--out", default="")
    rn.set_defaults(func=cmd_run)

    pr = sub.add_parser("probe", help="run the no-memory agent over a split")
    pr.add_argument("--split", default="probe", choices=sorted(T.SPLIT_LAYOUT))
    pr.add_argument("--backend", default="hf", choices=("hf", "reference"))
    pr.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    pr.add_argument("--max-steps", type=int, default=6)
    pr.add_argument("--temperature", type=float, default=0.0)
    pr.add_argument("--timeout", type=float, default=25.0)
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--out", default="")
    pr.set_defaults(func=cmd_probe)

    rp = sub.add_parser("report", help="build the report from finished runs")
    rp.add_argument("--runs", default="runs/exp")
    rp.add_argument("--out", default="runs/report")
    rp.add_argument("--checkpoint", type=int, default=50)
    rp.set_defaults(func=cmd_report)

    ls = sub.add_parser("tasks", help="list a split")
    ls.add_argument("--split", default="stream", choices=sorted(T.SPLIT_LAYOUT))
    ls.set_defaults(func=cmd_tasks)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
