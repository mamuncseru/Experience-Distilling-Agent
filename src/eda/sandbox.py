"""Sandboxed execution of agent code, with the instrument held at arm's length.

The isolation contract from ROADMAP.md is implemented here. Agent code runs in
a subprocess that:

  - is handed a *generated* script in a scratch directory, so `sys.path[0]` is
    that directory and no module of this project is importable;
  - runs with `PYTHONPATH` cleared, for the same reason;
  - reaches the instrument only through a pipe, so `RigCore` -- and with it the
    hidden rules, the signal model and the task's true answer -- lives in the
    parent process and is not present in the child's address space at all.

That last point is the one that matters. An in-process rig would leave the
answer key reachable by attribute access from any code the model writes, and a
single lucky introspection would silently invalidate every number the project
reports. Marshalling costs a few milliseconds per call and removes the failure
mode entirely.

This is a *research* sandbox. It contains honest mistakes and runaway loops,
not adversaries: resource limits and the import barrier are here to keep a bad
generation from wedging a 50-task run, and should not be relied on as a
security boundary against deliberately hostile code.
"""

from __future__ import annotations

import json
import os
import resource
import select
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field

#: Agent stdout shown back to the model. Generous enough for real diagnostics,
#: bounded so that `print(rig.sample(0, 4096))` cannot blow up the context.
MAX_STDOUT_CHARS = 4000

CHILD_SOURCE = r'''
import json, linecache, os, sys, traceback
import numpy as np

_IN, _OUT = int(sys.argv[2]), int(sys.argv[3])
_in = os.fdopen(_IN, "r")
_out = os.fdopen(_OUT, "w")


class RigError(Exception):
    """Base class for faults reported by the instrument."""


class NotArmedError(RigError):
    """Raised when an acquisition is attempted on a disarmed front-end."""


_EXC = {"RigError": RigError, "NotArmedError": NotArmedError}


def _rpc(method, *args):
    _out.write(json.dumps({"m": method, "a": args}) + "\n")
    _out.flush()
    line = _in.readline()
    if not line:
        raise RigError("instrument connection closed")
    reply = json.loads(line)
    if not reply["ok"]:
        raise _EXC.get(reply.get("kind"), RigError)(reply["err"])
    return reply["v"]


class Rig:
    """A multi-channel signal acquisition instrument."""

    def arm(self):
        """Arm the acquisition front-end."""
        return _rpc("arm")

    def settle(self):
        """Block until the analog front-end reports settled."""
        return _rpc("settle")

    def set_gain(self, ch, g):
        """Set the programmable-gain amplifier for channel ch."""
        return _rpc("set_gain", ch, g)

    def sample(self, ch, n):
        """Return n consecutive samples from channel ch."""
        return _rpc("sample", ch, n)

    def cal_const(self, ch):
        """Return the calibration constant for channel ch, in uV per count."""
        return _rpc("cal_const", ch)

    def status(self):
        """Return a dict of front-end status flags."""
        return _rpc("status")


rig = Rig()


def _run():
    with open(sys.argv[1]) as fh:
        source = fh.read()
    # Register the source so tracebacks can show the offending line even though
    # "<agent>" is not a real file.
    linecache.cache["<agent>"] = (len(source), None, source.splitlines(True), "<agent>")
    env = {
        "__name__": "__agent__",
        "np": np,
        "rig": rig,
        "Rig": Rig,
        "RigError": RigError,
        "NotArmedError": NotArmedError,
    }
    exec(compile(source, "<agent>", "exec"), env)
    fn = env.get("solve")
    if fn is None:
        raise NameError("your code must define a function solve(rig)")
    return fn(rig)


def _agent_traceback():
    """Format the traceback showing only the agent's own frames.

    The harness frames below `<agent>` are noise the model would otherwise
    spend turns reading, and they name paths inside this project.
    """
    kind, exc, tb = sys.exc_info()
    frames = [f for f in traceback.extract_tb(tb) if f.filename == "<agent>"]
    tail = "".join(traceback.format_exception_only(kind, exc))
    if not frames:
        return tail
    return "Traceback (most recent call last):\n" + "".join(traceback.format_list(frames)) + tail


try:
    value = _run()
    try:
        payload = {"done": True, "value": float(value)}
    except (TypeError, ValueError):
        payload = {"done": True, "value_repr": repr(value)[:200]}
except BaseException:
    payload = {"done": True, "error": _agent_traceback()}

_out.write(json.dumps(payload) + "\n")
_out.flush()
'''


@dataclass
class ExecResult:
    """The outcome of one execution. `stdout` and `error` are what the agent sees."""

    ok: bool
    value: float | None = None
    value_repr: str | None = None
    error: str | None = None
    stdout: str = ""
    rig_calls: int = 0
    wall_s: float = 0.0
    timed_out: bool = False

    def feedback(self) -> str:
        """The observation string fed back into the agent's next turn."""
        parts = []
        if self.stdout.strip():
            parts.append(f"stdout:\n{self.stdout.strip()}")
        if self.timed_out:
            parts.append("error: execution timed out")
        elif self.error:
            parts.append(f"error:\n{self.error.strip()}")
        elif self.value_repr is not None:
            parts.append(f"solve() returned {self.value_repr}, which is not a number")
        else:
            parts.append(f"solve() returned {self.value!r}")
        return "\n".join(parts) or "(no output)"


def _limits(cpu_s: int, mem_mb: int):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        soft = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        os.setsid()
    return apply


def run_code(
    code: str,
    core,
    timeout_s: float = 25.0,
    mem_mb: int = 3072,
) -> ExecResult:
    """Execute `code` against `core`, returning what `solve(rig)` produced."""
    workdir = tempfile.mkdtemp(prefix="eda-sbx-")
    started = time.time()
    try:
        child_path = os.path.join(workdir, "child.py")
        code_path = os.path.join(workdir, "agent_code.py")
        with open(child_path, "w") as fh:
            fh.write(CHILD_SOURCE)
        with open(code_path, "w") as fh:
            fh.write(code)

        to_child_r, to_child_w = os.pipe()
        from_child_r, from_child_w = os.pipe()

        env = dict(os.environ)
        env.pop("PYTHONPATH", None)          # the import barrier
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"

        out_f = open(os.path.join(workdir, "stdout.txt"), "w+")
        proc = subprocess.Popen(
            [sys.executable, child_path, code_path, str(to_child_r), str(from_child_w)],
            stdin=subprocess.DEVNULL, stdout=out_f, stderr=subprocess.STDOUT,
            pass_fds=(to_child_r, from_child_w), cwd=workdir, env=env,
            preexec_fn=_limits(int(timeout_s) + 5, mem_mb),
        )
        os.close(to_child_r)
        os.close(from_child_w)

        result = _serve(proc, core, from_child_r, to_child_w, started, timeout_s)

        os.close(from_child_r)
        try:
            os.close(to_child_w)
        except OSError:
            pass

        out_f.seek(0)
        stdout = out_f.read()
        out_f.close()

        result.stdout = _truncate(stdout)
        result.rig_calls = len(core.calls)
        result.wall_s = time.time() - started
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _serve(proc, core, from_child_r, to_child_w, started, timeout_s) -> ExecResult:
    """Answer instrument calls until the child reports a result or time runs out."""
    buf = b""
    while True:
        remaining = timeout_s - (time.time() - started)
        if remaining <= 0:
            _kill(proc)
            return ExecResult(ok=False, timed_out=True)

        ready, _, _ = select.select([from_child_r], [], [], remaining)
        if not ready:
            _kill(proc)
            return ExecResult(ok=False, timed_out=True)

        chunk = os.read(from_child_r, 1 << 16)
        if not chunk:
            _kill(proc)
            return ExecResult(ok=False, error="the process exited without returning a value")
        buf += chunk

        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if not line.strip():
                continue
            msg = json.loads(line)

            if msg.get("done"):
                _reap(proc)
                if "error" in msg:
                    return ExecResult(ok=False, error=msg["error"])
                if "value_repr" in msg:
                    return ExecResult(ok=False, value_repr=msg["value_repr"])
                return ExecResult(ok=True, value=msg["value"])

            try:
                value = core.call(msg["m"], *msg["a"])
                reply = {"ok": True, "v": value}
            except Exception as exc:
                reply = {"ok": False, "kind": type(exc).__name__, "err": str(exc)}
            os.write(to_child_w, (json.dumps(reply) + "\n").encode())


def _truncate(text: str) -> str:
    if len(text) <= MAX_STDOUT_CHARS:
        return text
    half = MAX_STDOUT_CHARS // 2
    return f"{text[:half]}\n... [{len(text) - MAX_STDOUT_CHARS} chars elided] ...\n{text[-half:]}"


def _kill(proc) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), 9)
    except (ProcessLookupError, PermissionError):
        proc.kill()
    _reap(proc)


def _reap(proc) -> None:
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
