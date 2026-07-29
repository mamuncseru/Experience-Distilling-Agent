"""Small text helpers shared by the agent, the abstractor and the memories.

They live here rather than in any one of those modules because all three need
them, and importing across them created a cycle
(coder -> memory -> abstract -> coder).
"""

from __future__ import annotations

import re

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    """Pull the code out of a model reply. Falls back to the raw text if unfenced."""
    blocks = _FENCE.findall(text)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def approx_tokens(text: str) -> int:
    """The token measure used for both budgeting and reporting.

    Deliberately one function used in both places: a budget enforced with one
    measure and reported with another is not a matched budget.
    """
    return max(1, len(text) // 4)
