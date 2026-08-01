"""Trajectory -> named, parameterized skill.

The step the whole project is named for. A working solution is handed back to
the model with instructions to refactor it into reusable functions, the result
is verified (see `verify`), and only then does anything reach disk.

Two failure modes this prompt is written against, both of which produce
libraries that look healthy and measure nothing:

  - **Over-specialisation.** The model wraps the exact task in a
    zero-argument function named after it. It passes its own task, and is
    never retrievable for anything else. The variant gate in `verify` catches
    the worst of these; the prompt's insistence on arguments prevents most.
  - **Over-generalisation.** The model invents a sprawling configurable helper
    that handles cases it has never seen and cannot test. It passes admission
    and then fails on the branches that were never exercised.

The instruction to *reuse* what is already in the library is what produces
composition depth greater than 1. Without it, every task grows a fresh
top-level function and the library becomes a flat pile of near-duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..textutil import extract_code
from .skill import (
    Skill,
    analyze,
    defined_functions,
    docstring_of,
    is_trivial_wrapper,
)
from .verify import Admission, verify

INSTRUCTIONS = """\
You solved this task:

    {prompt}

with this working code:

```python
{solution}
```
{existing}
Refactor it into reusable skills for a library you are building, so that future
tasks on this instrument cost you fewer attempts.

Rules:
  - Define one or more helper functions, then a `solve(rig)` that calls them
    and returns the same answer as before.
  - Helpers must take their specifics as ARGUMENTS -- channel, gain, sample
    count, frequency bounds. A helper with the numbers from this task baked in
    is useless on the next one and will be rejected.
  - Give each helper a precise name and a one-line docstring saying what it
    returns and in what units. The docstring is what future retrieval matches
    against, so describe the capability, not this task.
  - Prefer calling an existing library skill over rewriting its logic.
  - Encode what you learned about the instrument's actual behaviour, not what
    its manual says.
  - `rig` and `np` are in scope. Import nothing.

Reply with a single ```python block containing the helpers and `solve`.
"""


@dataclass
class Abstraction:
    block: str
    skills: list[Skill] = field(default_factory=list)
    admission: Admission = field(default_factory=lambda: Admission(False, "not attempted"))
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def ok(self) -> bool:
        return bool(self.admission) and bool(self.skills)


def _existing_block(store) -> str:
    skills = store.all() if store is not None else []
    if not skills:
        return ""
    lines = "\n".join(f"  {s.signature} — {s.description}" for s in skills)
    return f"\nSkills already in your library:\n\n{lines}\n"


def abstract(backend, task, solution: str, store=None, temperature: float = 0.0,
             timeout_s: float = 25.0) -> Abstraction:
    """Ask for a refactor, verify it, and return admissible skills."""
    messages = [
        {"role": "system", "content":
            "You distil working code into reusable, well-named, parameterized "
            "functions. You are precise about units and about what each function "
            "returns."},
        {"role": "user", "content": INSTRUCTIONS.format(
            prompt=task.prompt, solution=solution.strip(),
            existing=_existing_block(store))},
    ]
    completion = backend.generate(messages, temperature=temperature)
    block = extract_code(completion.text)

    result = Abstraction(
        block=block, llm_calls=1,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
    )

    # A refactor is *encouraged* to call an existing library skill rather than
    # rewrite it, which means the block on its own is not runnable. Resolve
    # those references from the library before verifying, or every well-behaved
    # composition fails admission with NameError.
    result.admission = verify(complete_block(block, store), task, timeout_s=timeout_s)
    if not result.admission:
        return result

    result.skills = _skills_from(block, task, store)
    if not result.skills:
        result.admission = Admission(False, "no new reusable function to store")
    return result


def complete_block(block: str, store) -> str:
    """Prepend library source for any skill the block calls but does not define."""
    if store is None:
        return block
    try:
        defined = set(defined_functions(block))
    except SyntaxError:
        return block

    needed = []
    for skill in store.all():
        if skill.name in defined:
            continue
        if _mentions(block, skill.name):
            needed.append(skill)
    if not needed:
        return block
    return store.render(needed) + "\n\n" + block


def _mentions(block: str, name: str) -> bool:
    import ast

    try:
        tree = ast.parse(block)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(tree))


def _skills_from(block: str, task, store) -> list[Skill]:
    """Turn every helper in a verified block into a Skill."""
    known_existing = {s.name for s in store.all()} if store is not None else set()
    helpers = [n for n in defined_functions(block) if n != "solve"]
    known = known_existing | set(helpers)

    skills = []
    for name in helpers:
        source = _slice(block, name)
        if source is None:
            continue
        # An identical redefinition of a library skill is not a new skill.
        existing = store.get(name) if store is not None else None
        if existing is not None and existing.source.strip() == source.strip():
            continue

        # A pass-through wrapper of one instrument call encodes nothing that
        # the API documentation does not already say, and it actively misleads
        # -- see `is_trivial_wrapper`.
        if is_trivial_wrapper(source, name):
            continue

        params, calls = analyze(source, name, known=known)
        doc = docstring_of(source, name)
        skills.append(Skill(
            name=name, source=source,
            description=doc.splitlines()[0].strip() if doc else f"helper {name}",
            params=params, calls=calls,
            origin_task=task.task_id,
        ))
    return skills


def _slice(block: str, name: str) -> str | None:
    """Extract one top-level function's source from a block."""
    import ast

    tree = ast.parse(block)
    lines = block.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            end = getattr(node, "end_lineno", None) or len(lines)
            return "\n".join(lines[node.lineno - 1:end])
    return None
