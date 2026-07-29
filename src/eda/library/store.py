"""On-disk skill library.

Skills are real files, written to disk and read back, one `.py` plus one
`.meta.json` per skill. Nothing is kept only in memory.

That is a deliberate constraint rather than an implementation detail. "Stored
to disk, then retrieved" is the thing being claimed, and the disk round-trip is
where a surprising number of plausible designs quietly break -- a skill that
depends on a closure, a module-level import, or a name that only existed in the
generating process will pass every in-memory test and fail the moment it is
reloaded into a fresh run.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .skill import Skill, call_graph_depth

PREAMBLE = '"""Skills learned from experience. Generated -- do not edit by hand."""\n'


class SkillStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.skills_dir = self.root / "skills"
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._skills: dict[str, Skill] = {}
        self.load()

    # ------------------------------------------------------------------- io

    def _paths(self, name: str) -> tuple[Path, Path]:
        return self.skills_dir / f"{name}.py", self.skills_dir / f"{name}.meta.json"

    def add(self, skill: Skill) -> Skill:
        """Write a skill to disk, superseding any earlier version of the name."""
        existing = self._skills.get(skill.name)
        if existing is not None:
            skill.version = existing.version + 1
            skill.stats = existing.stats
        py, meta = self._paths(skill.name)
        py.write_text(skill.source if skill.source.endswith("\n") else skill.source + "\n")
        meta.write_text(json.dumps(skill.to_meta(), indent=2))
        self._skills[skill.name] = skill
        self._write_index()
        return skill

    def update(self, skill: Skill) -> None:
        """Persist mutated metadata (stats, deprecation) without touching source."""
        _, meta = self._paths(skill.name)
        meta.write_text(json.dumps(skill.to_meta(), indent=2))
        self._skills[skill.name] = skill
        self._write_index()

    def load(self) -> None:
        self._skills.clear()
        for py in sorted(self.skills_dir.glob("*.py")):
            meta_path = py.with_suffix(".meta.json")
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text())
            self._skills[meta["name"]] = Skill.from_meta(meta, py.read_text())

    def _write_index(self) -> None:
        (self.root / "index.json").write_text(json.dumps({
            "n_skills": len(self.active()),
            "n_deprecated": len(self) - len(self.active()),
            "call_graph_depth": self.composition_depth(),
            "skills": [
                {
                    "name": s.name, "signature": s.signature,
                    "description": s.description, "calls": list(s.calls),
                    "origin_task": s.origin_task, "version": s.version,
                    "deprecated": s.deprecated,
                    "retrieved": s.stats.retrieved, "called": s.stats.called,
                    "distinct_args": s.stats.distinct_args,
                    "utility": round(s.stats.utility, 3),
                }
                for s in self.all(include_deprecated=True)
            ],
        }, indent=2))

    # --------------------------------------------------------------- access

    def __len__(self) -> int:
        return len(self._skills)

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def all(self, include_deprecated: bool = False) -> list[Skill]:
        rows = self._skills.values()
        if not include_deprecated:
            rows = [s for s in rows if not s.deprecated]
        return sorted(rows, key=lambda s: s.name)

    def active(self) -> list[Skill]:
        return self.all()

    def composition_depth(self) -> int:
        return call_graph_depth({s.name: s for s in self.all()})

    # ------------------------------------------------------------ rendering

    def render(self, skills: list[Skill]) -> str:
        """The source block injected into the agent's prompt.

        Dependencies are pulled in transitively and emitted before their
        callers, so the block is always executable on its own -- a retrieved
        skill whose helper was left behind is a syntactically valid prompt that
        fails at runtime, and the agent would burn attempts on it.
        """
        ordered: list[Skill] = []
        seen: set[str] = set()

        def visit(skill: Skill) -> None:
            if skill.name in seen:
                return
            seen.add(skill.name)
            for dep in skill.calls:
                target = self._skills.get(dep)
                if target is not None and not target.deprecated:
                    visit(target)
            ordered.append(skill)

        for s in skills:
            visit(s)
        return "\n\n".join(s.source.rstrip() for s in ordered)

    def module_text(self) -> str:
        return PREAMBLE + "\n\n" + self.render(self.all()) + "\n"

    def snapshot(self, dest: str | Path) -> Path:
        """Copy the library as it stands. Used to freeze it at a checkpoint."""
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.root, dest)
        return dest

    def stats(self) -> dict:
        active = self.all()
        return {
            "n_skills": len(active),
            "n_deprecated": len(self) - len(active),
            "composition_depth": self.composition_depth(),
            "total_retrieved": sum(s.stats.retrieved for s in active),
            "total_called": sum(s.stats.called for s in active),
            "mean_distinct_args": round(
                sum(s.stats.distinct_args for s in active) / len(active), 2
            ) if active else 0.0,
            "never_called": [s.name for s in active if s.stats.called == 0],
        }
