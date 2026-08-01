"""Keeping the library from drowning in its own output.

A library that only ever grows develops three problems, all of which show up as
a curve that rises and then sags, and none of which is visible in the success
rate alone:

  - **Near-duplicates.** The same procedure re-derived under a new name on a
    later task. They split retrieval between them, so the right capability
    ranks lower than it should even though it is present twice.
  - **Bad skills that keep getting retrieved.** A skill that passed admission
    on the task that produced it but is wrong in general. Every retrieval of it
    is a wasted attempt, and it crowds out a correct neighbour.
  - **Unbounded growth.** Retrieval quality degrades as the pool grows, so a
    library that never forgets eventually retrieves worse than a small one.

Deduplication compares **alpha-renamed ASTs**, not source text. Two skills that
differ only in variable naming or formatting are the same skill, and comparing
raw text would miss nearly all of them -- the model rarely reproduces its own
formatting exactly.

The one hard constraint: a skill that an active skill calls is never removed.
Breaking a dependency turns a working library entry into a NameError at
retrieval time, which costs the agent an attempt and looks like a reasoning
failure.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

from .skill import Skill
from .store import SkillStore


@dataclass(frozen=True)
class CurationPolicy:
    #: Hard cap on active skills. Eviction is by utility, then by never-called.
    max_skills: int = 40
    #: Attempts a skill must take part in before its utility is judged.
    min_uses_before_judging: int = 3
    #: Below this success share, a judged skill is deprecated.
    min_utility: float = 0.34
    dedup: bool = True

    @classmethod
    def off(cls) -> "CurationPolicy":
        """The `skills-no-curation` ablation: admit everything, forget nothing."""
        return cls(max_skills=10**9, min_uses_before_judging=10**9,
                   min_utility=0.0, dedup=False)


class _Normalise(ast.NodeTransformer):
    """Alpha-rename locals so naming and formatting differences collapse."""

    def __init__(self) -> None:
        self._names: dict[str, str] = {}

    def _rename(self, name: str) -> str:
        if name not in self._names:
            self._names[name] = f"v{len(self._names)}"
        return self._names[name]

    def visit_FunctionDef(self, node):                      # noqa: N802
        node.name = "f"
        node.args = self.visit(node.args)
        node.body = [self.visit(n) for n in node.body]
        node.decorator_list = []
        # Drop the docstring: prose differences are not behavioural differences.
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            node.body = node.body[1:] or [ast.Pass()]
        return node

    def visit_arg(self, node):                              # noqa: N802
        node.arg = self._rename(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node):                             # noqa: N802
        # Only rename things bound locally; a call to another skill, or to a
        # numpy attribute, must keep its identity or unrelated skills collapse.
        if node.id in self._names or isinstance(node.ctx, ast.Store):
            node.id = self._rename(node.id)
        return node


def fingerprint(skill: Skill) -> str | None:
    """A behaviour-ish identity for a skill. None when it cannot be parsed."""
    try:
        tree = ast.parse(skill.source)
    except SyntaxError:
        return None
    target = next((n for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == skill.name), None)
    if target is None:
        return None
    return ast.dump(ast.fix_missing_locations(_Normalise().visit(target)))


def find_duplicate(skill: Skill, store: SkillStore) -> Skill | None:
    """An existing active skill with the same normalised body, if any."""
    mine = fingerprint(skill)
    if mine is None:
        return None
    for other in store.all():
        if other.name == skill.name:
            continue
        if fingerprint(other) == mine:
            return other
    return None


def _depended_on(store: SkillStore) -> set[str]:
    """Names called by some active skill. These may never be removed."""
    needed: set[str] = set()
    for skill in store.all():
        needed.update(skill.calls)
    return needed


def curate(store: SkillStore, policy: CurationPolicy) -> dict:
    """Deduplicate, deprecate what does not work, and bound growth."""
    actions = {"deduplicated": [], "deprecated": [], "evicted": []}
    protected = _depended_on(store)

    def retire(skill: Skill, reason: str, bucket: str) -> bool:
        if skill.name in protected:
            return False                    # an active skill depends on it
        skill.deprecated = True
        skill.deprecation_reason = reason
        store.update(skill)
        actions[bucket].append({"name": skill.name, "reason": reason})
        return True

    if policy.dedup:
        seen: dict[str, Skill] = {}
        for skill in store.all():
            fp = fingerprint(skill)
            if fp is None:
                continue
            twin = seen.get(fp)
            if twin is None:
                seen[fp] = skill
                continue
            # Keep the one that has proved more useful; ties go to the older.
            loser, keeper = ((skill, twin)
                             if (twin.stats.called, -twin.version) >=
                                (skill.stats.called, -skill.version)
                             else (twin, skill))
            if retire(loser, f"duplicate of {keeper.name}", "deduplicated"):
                seen[fp] = keeper

    for skill in store.all():
        uses = skill.stats.solved_with + skill.stats.failed_with
        if uses >= policy.min_uses_before_judging and skill.stats.utility < policy.min_utility:
            retire(skill, f"utility {skill.stats.utility:.2f} over {uses} uses",
                   "deprecated")

    active = store.all()
    if len(active) > policy.max_skills:
        protected = _depended_on(store)
        # Worst first: never-called before called, then by utility.
        ranked = sorted(active, key=lambda s: (s.stats.called > 0, s.stats.utility,
                                               s.stats.retrieved))
        for skill in ranked:
            if len(store.all()) <= policy.max_skills:
                break
            retire(skill, "library size cap", "evicted")

    return actions
