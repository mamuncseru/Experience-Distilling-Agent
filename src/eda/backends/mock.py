"""Deterministic offline backends. Tests and CI must run with no GPU, no network."""

from __future__ import annotations

import time
from typing import Callable, Sequence

from .base import Completion, Message


def _count(text: str) -> int:
    """A stand-in token count. Stable and monotone in length, which is all the
    matched-budget accounting needs from a mock."""
    return max(1, len(text) // 4)


class ScriptedBackend:
    """Replays a fixed list of responses, cycling if exhausted."""

    def __init__(self, responses: Sequence[str], name: str = "mock-scripted") -> None:
        self.name = name
        self._responses = list(responses)
        self.calls = 0
        self.seen: list[list[Message]] = []

    def generate(self, messages, max_new_tokens=900, temperature=0.0, seed=None) -> Completion:
        self.seen.append(list(messages))
        text = self._responses[self.calls % len(self._responses)]
        self.calls += 1
        prompt = "\n".join(m["content"] for m in messages)
        return Completion(text, _count(prompt), _count(text))


class FunctionBackend:
    """Delegates to a callable — for mocks whose reply depends on the prompt."""

    def __init__(self, fn: Callable[[Sequence[Message], int], str],
                 name: str = "mock-function") -> None:
        self.name = name
        self._fn = fn
        self.calls = 0

    def generate(self, messages, max_new_tokens=900, temperature=0.0, seed=None) -> Completion:
        text = self._fn(messages, self.calls)
        self.calls += 1
        prompt = "\n".join(m["content"] for m in messages)
        return Completion(text, _count(prompt), _count(text))


class LedgeredBackend:
    """Wraps a backend so every call is charged to a `CallLedger`.

    Composition rather than inheritance so the ledger cannot be bypassed by an
    agent constructing a bare backend: the runner only ever hands out wrapped
    ones.
    """

    def __init__(self, inner, ledger) -> None:
        self._inner = inner
        self._ledger = ledger
        self.name = inner.name

    def generate(self, messages, max_new_tokens=900, temperature=0.0, seed=None) -> Completion:
        started = time.time()
        out = self._inner.generate(messages, max_new_tokens, temperature, seed)
        self._ledger.record(self.name, out.prompt_tokens, out.completion_tokens,
                            time.time() - started)
        return out
