"""CallLedger — the single source of truth for compute spent.

Every LLM call in the project is charged here, by the backend itself, at the
point of generation. No agent reports its own cost.

That matters more than it sounds. The headline claim is that a skill library
lets an agent finish in fewer steps; the obvious rebuttal is that retrieval
made each step more expensive, so the win is a budget difference rather than a
capability difference. An agent that tallies its own spend can be wrong about
that in its own favour without anyone noticing. Charging at the backend makes
the comparison mechanical.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Call:
    tag: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    wall_s: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class CallLedger:
    calls: list[Call] = field(default_factory=list)
    _tag: str = "unscoped"

    def scope(self, tag: str) -> "CallLedger":
        """Charge subsequent calls to `tag` (typically a task id)."""
        self._tag = tag
        return self

    def record(self, model: str, prompt_tokens: int, completion_tokens: int,
               wall_s: float) -> Call:
        call = Call(self._tag, model, int(prompt_tokens), int(completion_tokens),
                    float(wall_s))
        self.calls.append(call)
        return call

    # ------------------------------------------------------------ reporting

    def totals(self, tag: str | None = None) -> dict:
        rows = self.calls if tag is None else [c for c in self.calls if c.tag == tag]
        return {
            "llm_calls": len(rows),
            "prompt_tokens": sum(c.prompt_tokens for c in rows),
            "completion_tokens": sum(c.completion_tokens for c in rows),
            "total_tokens": sum(c.total_tokens for c in rows),
            "llm_wall_s": round(sum(c.wall_s for c in rows), 3),
        }

    def by_tag(self) -> dict[str, dict]:
        tags = defaultdict(list)
        for c in self.calls:
            tags[c.tag].append(c)
        return {t: self.totals(t) for t in tags}

    def reset(self) -> None:
        self.calls.clear()
