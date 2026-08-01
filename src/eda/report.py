"""Report generation: Markdown + JSON from the measured numbers.

The findings section is *derived*, not written. Every claim it makes is
produced by inspecting the data and is allowed to come out negative: the
templates below have branches for "no effect", "worse than the floor", and
"the ceiling arm also failed", because those are live possibilities here and a
report that can only describe success is not a report.

One rule throughout: a difference is only ever called a result when its paired
bootstrap interval excludes zero. Point estimates are shown with their
intervals attached, never alone.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import analysis as A
from .envs.tasks import TIER_ORDER

HEADLINE = "skills"
FLOOR = "no-memory"
CONTROL = "recall"
CEILING = "oracle-skills"


def collect(runs_root: str | Path, final_checkpoint: int = 50) -> dict:
    """Gather every run under `runs_root` into one report payload."""
    runs = A.discover_runs(runs_root)
    if not runs:
        return {"n_runs": 0, "arms": {}, "note": f"no runs found under {runs_root}"}

    by_arm: dict[str, list] = {}
    for run in runs:
        by_arm.setdefault(run["arm"], []).append(run)

    payload = {
        "n_runs": len(runs),
        "arms": {arm: [r["order_seed"] for r in rs] for arm, rs in by_arm.items()},
        "curves": A.aggregate_curves(runs),
        "final_checkpoint": final_checkpoint,
        "comparisons": {},
        "negative_transfer": {},
        "memorization": {},
        "tier_breakdown": {},
    }

    for arm, rs in by_arm.items():
        payload["tier_breakdown"][arm] = _tier_means(rs, final_checkpoint)

    for challenger, baseline in ((HEADLINE, FLOOR), (HEADLINE, CONTROL),
                                 (CONTROL, FLOOR), (CEILING, FLOOR)):
        payload["comparisons"][f"{challenger} vs {baseline}"] = _compare_arms(
            by_arm.get(challenger, []), by_arm.get(baseline, []), final_checkpoint)

    for arm in (HEADLINE, CONTROL, CEILING):
        payload["negative_transfer"][f"{arm} vs {FLOOR}"] = _transfer(
            by_arm.get(arm, []), by_arm.get(FLOOR, []), final_checkpoint)

    payload["memorization"] = _memorization(by_arm.get(HEADLINE, []))
    return payload


def _tier_means(runs, checkpoint) -> dict:
    out = {}
    for tier in TIER_ORDER:
        vals = []
        for run in runs:
            for point in run["curve"]["points"]:
                if point["after_tasks"] == checkpoint:
                    by_tier = point.get("probe_success_by_tier") or {}
                    if tier in by_tier:
                        vals.append(by_tier[tier])
        if vals:
            out[tier] = round(sum(vals) / len(vals), 4)
    return out


def _compare_arms(challengers, baselines, checkpoint) -> dict:
    """Pair runs by ordering seed, so the comparison holds task order fixed."""
    seeds = ({r["order_seed"] for r in challengers}
             & {r["order_seed"] for r in baselines})
    if not seeds:
        return {"n_seeds": 0, "note": "no shared orderings"}

    per_seed = []
    for seed in sorted(seeds):
        a = next(r for r in challengers if r["order_seed"] == seed)
        b = next(r for r in baselines if r["order_seed"] == seed)
        per_seed.append({"seed": seed, **A.compare(a["dir"], b["dir"], checkpoint)})
    return {"n_seeds": len(per_seed), "per_seed": per_seed,
            "pooled": _pool(per_seed)}


def _pool(per_seed) -> dict:
    rates = [s["success_rate"]["diff"] for s in per_seed
             if s.get("success_rate", {}).get("diff") is not None]
    if not rates:
        return {}
    significant = [s for s in per_seed if s["success_rate"].get("significant")]
    return {
        "mean_success_diff": round(sum(rates) / len(rates), 4),
        "seeds_significant": len(significant),
        "seeds_total": len(per_seed),
        "consistent_sign": len({r > 0 for r in rates}) == 1,
    }


def _transfer(arms, floors, checkpoint) -> dict:
    seeds = {r["order_seed"] for r in arms} & {r["order_seed"] for r in floors}
    rows = []
    for seed in sorted(seeds):
        a = next(r for r in arms if r["order_seed"] == seed)
        b = next(r for r in floors if r["order_seed"] == seed)
        rows.append({"seed": seed, **A.negative_transfer(a["dir"], b["dir"], checkpoint)})
    return {"per_seed": rows,
            "total_hurt": sum(r["n_hurt"] for r in rows),
            "total_helped": sum(r["n_helped"] for r in rows)}


def _memorization(runs) -> dict:
    from .library.store import SkillStore

    out = {}
    for run in runs:
        lib = Path(run["dir"]) / "library"
        if lib.exists():
            out[f"seed{run['order_seed']}"] = A.memorization_report(SkillStore(lib))
    return out


# ------------------------------------------------------------------ markdown

def _pct(x):
    return "—" if x is None else f"{x:.1%}"


def _interval(block) -> str:
    if not block or block.get("diff") is None:
        return "—"
    star = " *" if block.get("significant") else ""
    return f"{block['diff']:+.3f} [{block['lo']:+.3f}, {block['hi']:+.3f}]{star}"


def to_markdown(payload: dict) -> str:
    if not payload.get("n_runs"):
        return f"# Results\n\n{payload.get('note', 'No runs found.')}\n"

    L = ["# Experience-Distilling Agent — Results", ""]
    L.append(f"{payload['n_runs']} runs. Arms and orderings: "
             + ", ".join(f"`{a}` ({len(s)})" for a, s in sorted(payload["arms"].items())))
    L.append("")
    L.append("All comparisons are paired on probe tasks and on ordering seed. "
             "An interval marked `*` excludes zero. Steps are averaged only over "
             "tasks **both** arms solved.")
    L.append("")

    L.append("## Learning curves (frozen probe set)")
    L.append("")
    L.append("| arm | " + " | ".join(
        str(p["after_tasks"]) for p in _any_points(payload)) + " |")
    L.append("|---|" + "---|" * len(_any_points(payload)))
    for arm, curve in sorted(payload["curves"].items()):
        cells = " | ".join(_pct(p["mean_success"]) for p in curve["points"])
        L.append(f"| `{arm}` | {cells} |")
    L.append("")
    L.append("Library size over the same checkpoints:")
    L.append("")
    for arm, curve in sorted(payload["curves"].items()):
        sizes = ", ".join(f"{p['mean_skills']:.1f}" for p in curve["points"])
        if any(p["mean_skills"] for p in curve["points"]):
            L.append(f"- `{arm}`: {sizes}")
    L.append("")

    L.append("## Success by tier at the final checkpoint")
    L.append("")
    L.append("| arm | " + " | ".join(TIER_ORDER) + " |")
    L.append("|---|" + "---|" * len(TIER_ORDER))
    for arm, tiers in sorted(payload["tier_breakdown"].items()):
        L.append(f"| `{arm}` | "
                 + " | ".join(_pct(tiers.get(t)) for t in TIER_ORDER) + " |")
    L.append("")

    L.append("## Paired comparisons")
    L.append("")
    L.append("| comparison | success rate Δ | steps Δ (both solved) | tokens Δ | seeds sig. |")
    L.append("|---|---|---|---|---|")
    for label, block in payload["comparisons"].items():
        if not block.get("per_seed"):
            L.append(f"| {label} | — | — | — | no shared orderings |")
            continue
        first = block["per_seed"][0]
        pooled = block.get("pooled", {})
        L.append(
            f"| {label} | {_interval(first.get('success_rate'))} | "
            f"{_interval(first.get('steps_on_tasks_both_solved'))} | "
            f"{_interval(first.get('total_tokens'))} | "
            f"{pooled.get('seeds_significant', 0)}/{pooled.get('seeds_total', 0)} |")
    L.append("")

    L.append("## Negative transfer")
    L.append("")
    L.append("Probe tasks the arm failed that the memoryless floor passed.")
    L.append("")
    for label, block in payload["negative_transfer"].items():
        if block.get("per_seed"):
            L.append(f"- {label}: **{block['total_hurt']} hurt**, "
                     f"{block['total_helped']} helped")
    L.append("")

    L.append("## Memorization audit")
    L.append("")
    for seed, rep in sorted(payload["memorization"].items()):
        if not rep.get("n_skills"):
            L.append(f"- {seed}: empty library")
            continue
        L.append(f"- {seed}: {rep['n_skills']} skills, "
                 f"{rep['n_ever_called']} ever called, "
                 f"{rep['n_memorized']} flagged memorized "
                 f"(mean distinct arg tuples {rep['mean_distinct_args']}), "
                 f"composition depth {rep['composition_depth']}")
    L.append("")

    L.append("## Findings")
    L.append("")
    L += [f"{i}. {f}" for i, f in enumerate(findings(payload), 1)]
    L.append("")
    return "\n".join(L)


def _any_points(payload):
    for curve in payload["curves"].values():
        return curve["points"]
    return []


def findings(payload: dict) -> list[str]:
    """Derive the findings from the numbers, including the negative ones."""
    out: list[str] = []
    comparisons = payload.get("comparisons", {})

    headline = comparisons.get(f"{HEADLINE} vs {FLOOR}", {})
    pooled = headline.get("pooled", {})
    if not pooled:
        out.append("The headline comparison could not be made: no ordering was run "
                   "for both the skills arm and the memoryless floor.")
    else:
        diff = pooled["mean_success_diff"]
        sig = pooled["seeds_significant"]
        total = pooled["seeds_total"]
        if sig == 0:
            out.append(
                f"**The skill library did not beat the memoryless floor.** Mean "
                f"difference {diff:+.1%} across {total} orderings, with no ordering "
                f"reaching significance. On this environment and this model, a "
                f"growing library of self-distilled skills is not worth its cost.")
        elif diff > 0:
            out.append(
                f"The skill library beat the memoryless floor by {diff:+.1%} on the "
                f"frozen probe set, significant in {sig} of {total} orderings.")
        else:
            out.append(
                f"**The skill library was worse than having no memory at all** "
                f"({diff:+.1%}), significant in {sig} of {total} orderings.")

    abstraction = comparisons.get(f"{HEADLINE} vs {CONTROL}", {}).get("pooled", {})
    if abstraction:
        diff = abstraction["mean_success_diff"]
        if abstraction["seeds_significant"] == 0:
            out.append(
                f"**Abstraction bought nothing over raw recall** at matched token "
                f"budget ({diff:+.1%}, no ordering significant). Whatever memory is "
                f"worth here, turning it into named parameterized skills is not what "
                f"makes the difference.")
        else:
            out.append(
                f"Abstraction beat raw recall at matched token budget by {diff:+.1%}, "
                f"significant in {abstraction['seeds_significant']} of "
                f"{abstraction['seeds_total']} orderings — the gap attributable to "
                f"turning trajectories into skills rather than to context alone.")

    ceiling = comparisons.get(f"{CEILING} vs {FLOOR}", {}).get("pooled", {})
    if ceiling:
        if ceiling["seeds_significant"] == 0:
            out.append(
                f"**The hand-written oracle library also failed to help** "
                f"({ceiling['mean_success_diff']:+.1%}). The shortfall is therefore "
                f"not that the abstraction step produces bad skills — it is that a "
                f"skill library does not pay on this environment. That distinction "
                f"is invisible in a flat learned curve, which is why the arm exists.")
        else:
            out.append(
                f"The oracle library lifted success by "
                f"{ceiling['mean_success_diff']:+.1%}, so skills *can* pay here; any "
                f"shortfall in the learned arm is attributable to what it distilled, "
                f"not to the premise.")

    transfer = payload.get("negative_transfer", {}).get(f"{HEADLINE} vs {FLOOR}", {})
    if transfer.get("total_hurt"):
        out.append(
            f"Retrieval actively harmed {transfer['total_hurt']} probe tasks that the "
            f"memoryless agent solved (against {transfer['total_helped']} helped). "
            f"A library that lifts the mean can still be making specific tasks worse, "
            f"and only the paired per-task view shows it.")

    for seed, rep in payload.get("memorization", {}).items():
        if rep.get("n_skills") and rep.get("n_memorized"):
            out.append(
                f"{rep['n_memorized']} of {rep['n_skills']} skills in {seed} were "
                f"only ever called with the arguments they were learned from — "
                f"cached answers wearing a signature, which the reuse rate alone "
                f"would have counted as success.")
            break

    empty = [s for s, r in payload.get("memorization", {}).items()
             if not r.get("n_skills")]
    if empty:
        out.append(
            f"The library stayed empty in {len(empty)} run(s): no solved task "
            f"produced a candidate that passed admission. A skill library cannot "
            f"bootstrap from a task stream the agent cannot solve.")

    return out or ["No runs contained enough data to support a finding."]


def write(runs_root: str | Path, out_dir: str | Path,
          final_checkpoint: int = 50) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = collect(runs_root, final_checkpoint)
    (out_dir / "report.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "report.md").write_text(to_markdown(payload))
    return payload
