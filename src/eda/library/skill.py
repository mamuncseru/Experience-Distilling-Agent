"""What a skill *is*: a named, parameterized function plus its provenance.

Two of the project's metrics are computed here rather than asserted, both by
walking the AST of code the agent actually wrote:

  - **Composition depth** — which skills call which other skills. A library
    whose entries never reference each other is a flat cache, not a library.
  - **Argument diversity** — the distinct argument tuples a skill is invoked
    with. This is the memorization test. A skill only ever called with the
    arguments it was learned from is a cached answer wearing a function
    signature, and it will not survive the held-out combinations. Reuse counts
    are the number normally reported, and on their own they cannot tell the two
    apart.
"""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass, field


@dataclass
class SkillStats:
    retrieved: int = 0              # offered to the agent
    called: int = 0                 # actually invoked in an accepted solution
    solved_with: int = 0            # accepted solutions that called it
    failed_with: int = 0            # failed attempts that called it
    arg_tuples: list[str] = field(default_factory=list)

    @property
    def distinct_args(self) -> int:
        return len(set(self.arg_tuples))

    @property
    def utility(self) -> float:
        """Fraction of attempts using this skill that succeeded."""
        total = self.solved_with + self.failed_with
        return self.solved_with / total if total else 0.0


@dataclass
class Skill:
    name: str
    source: str
    description: str
    params: tuple[str, ...] = ()
    calls: tuple[str, ...] = ()          # other skills this one invokes
    origin_task: str = ""
    origin_step: int = 0
    tests: list[dict] = field(default_factory=list)
    stats: SkillStats = field(default_factory=SkillStats)
    deprecated: bool = False
    deprecation_reason: str = ""
    version: int = 1

    @property
    def signature(self) -> str:
        return f"{self.name}({', '.join(self.params)})"

    def header(self) -> str:
        """The one-line form used for retrieval and for the prompt's index."""
        return f"{self.signature} — {self.description}"

    # ------------------------------------------------------------ (de)serialise

    def to_meta(self) -> dict:
        d = asdict(self)
        d.pop("source")                   # the .py file is the source of truth
        d["params"] = list(self.params)
        d["calls"] = list(self.calls)
        return d

    @classmethod
    def from_meta(cls, meta: dict, source: str) -> "Skill":
        meta = dict(meta)
        stats = SkillStats(**meta.pop("stats", {}))
        return cls(source=source, stats=stats,
                   params=tuple(meta.pop("params", ())),
                   calls=tuple(meta.pop("calls", ())), **meta)

    def __str__(self) -> str:
        return json.dumps(self.to_meta(), indent=2)


# --------------------------------------------------------------- AST analysis

def analyze(source: str, name: str,
            known: set[str] | None = None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (parameter names, names of other functions called) for `name`.

    Pass `known` -- the set of skills already in the library -- to keep the call
    graph to real skill-to-skill edges. Without it every `len()` and `float()`
    becomes an edge and the composition-depth metric measures nothing.
    """
    tree = ast.parse(source)
    target = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            target = node
            break
    if target is None:
        raise ValueError(f"source does not define a top-level function {name!r}")

    args = target.args
    params = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg:
        params.append("*" + args.vararg.arg)
    if args.kwarg:
        params.append("**" + args.kwarg.arg)

    called = []
    for node in ast.walk(target):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            callee = node.func.id
            if callee == name or callee in called:
                continue
            if known is not None and callee not in known:
                continue
            called.append(callee)
    return tuple(params), tuple(called)


def is_trivial_wrapper(source: str, name: str) -> bool:
    """True if `name` merely forwards one instrument call and adds nothing.

    Measured harm, not tidiness. A smoke run admitted six of these -- arm_rig
    wrapping rig.arm(), set_gain wrapping rig.set_gain() -- and frozen-probe
    success fell from 83% to 0%. They cost retrieval slots and context, and
    worse, they *induce* behaviour: offered a set_gain wrapper on an easy task
    that never needed a gain change, the model called it, and rule 2 silently
    disarmed the front-end. The library manufactured a failure out of a task it
    had previously passed.

    A wrapper is trivial when its body is a single call whose arguments are all
    plain names or literals. Real helpers compute something with the result.
    """
    for node in ast.parse(source).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name != name:
            continue

        body = node.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]                       # drop the docstring
        if len(body) != 1:
            return False

        stmt = body[0]
        call = (stmt.value if isinstance(stmt, ast.Expr)
                else stmt.value if isinstance(stmt, ast.Return) else None)
        if not isinstance(call, ast.Call):
            return False
        return all(isinstance(a, (ast.Name, ast.Constant)) for a in call.args) and \
            all(isinstance(k.value, (ast.Name, ast.Constant)) for k in call.keywords)
    return False


def defined_functions(source: str) -> list[str]:
    tree = ast.parse(source)
    return [n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def docstring_of(source: str, name: str) -> str:
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return (ast.get_docstring(node) or "").strip()
    return ""


def extract_skill_calls(source: str, known: set[str]) -> list[tuple[str, str]]:
    """Find calls to known skills in `source`, with their literal arguments.

    Returns (skill_name, argument_signature) pairs. The argument signature is
    what feeds the diversity metric, so it records the *values* passed, not the
    parameter names -- `read_calibrated(1, 8, 512)` and `read_calibrated(2, 4,
    1024)` must be distinguishable, and both must be distinguishable from a
    call whose arguments are computed rather than literal.

    A name the solution *defines itself* is never counted, even when it matches
    a library skill. An agent that rewrites `read_calibrated` from scratch has
    reused nothing, and counting that as reuse inflates the headline metric
    with exactly the behaviour the library is supposed to replace.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    shadowed = {n.name for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    known = set(known) - shadowed

    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in known:
            continue
        parts = [_literal(a) for a in node.args]
        parts += [f"{kw.arg}={_literal(kw.value)}" for kw in node.keywords]
        found.append((node.func.id, "(" + ", ".join(parts) + ")"))
    return found


def _literal(node: ast.AST) -> str:
    try:
        return repr(ast.literal_eval(node))
    except (ValueError, SyntaxError, TypeError):
        return "<expr>"


def call_graph_depth(skills: dict[str, "Skill"]) -> int:
    """Longest chain of skills calling skills. 1 means a flat library."""
    memo: dict[str, int] = {}

    def depth(name: str, seen: frozenset[str]) -> int:
        if name in memo:
            return memo[name]
        if name in seen:
            return 0                       # a cycle contributes nothing
        skill = skills.get(name)
        if skill is None:
            return 0
        inner = [depth(c, seen | {name}) for c in skill.calls if c in skills]
        result = 1 + max(inner, default=0)
        memo[name] = result
        return result

    return max((depth(n, frozenset()) for n in skills), default=0)
