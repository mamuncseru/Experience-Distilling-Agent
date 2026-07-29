"""One interface for every text generator, so arms differ only in their agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

Message = dict           # {"role": "system"|"user"|"assistant", "content": str}


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int


class LLMBackend(Protocol):
    name: str

    def generate(
        self,
        messages: Sequence[Message],
        max_new_tokens: int = 900,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> Completion: ...
