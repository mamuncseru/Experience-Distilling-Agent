"""A backend that emits the canonical solution. Not an arm -- a harness check.

`ReferenceBackend` reads the task straight out of the prompt and replies with
correct code. It exists so the runner, sandbox, grader and agent loop can be
verified end to end with no GPU: if this does not score 100%, the failure is in
the harness and any model result measured through it would be meaningless.
"""

from __future__ import annotations

import re

from ..envs import tasks as T
from .base import Completion

_TASK_LINE = re.compile(r"^TASK\. (.+)$", re.MULTILINE)

#: Prompt text -> (family, params), built once from every split.
_INDEX: dict[str, tuple[str, dict]] = {}


def _index() -> dict[str, tuple[str, dict]]:
    if not _INDEX:
        for split in T.SPLIT_LAYOUT:
            for task in T.generate(split):
                _INDEX[task.prompt] = (task.family, task.params)
    return _INDEX


CANONICAL_READ = """\
    def read_calibrated(ch, gain, n):
        rig.set_gain(ch, gain)
        rig.settle()
        rig.arm()
        raw = np.asarray(rig.sample(ch, n), dtype=float)
        k = rig.cal_const(ch)
        return raw * k / gain

    def detrend(x):
        t = np.arange(len(x)) / 512.0
        return x - np.polyval(np.polyfit(t, x, 1), t)

    def band_power(x, lo, hi):
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(len(x), 1.0 / 512.0)
        P = (2.0 / len(x) ** 2) * np.abs(X) ** 2
        return float(np.sum(P[(f >= lo) & (f < hi)]))

    def rms(x):
        return float(np.sqrt(np.mean(x ** 2)))
"""

_BODIES = {
    "rms_uv": "    return rms(read_calibrated({ch}, {gain}, {n}))",
    "peak_to_peak_uv": (
        "    x = read_calibrated({ch}, {gain}, {n})\n"
        "    return float(np.max(x) - np.min(x))"
    ),
    "band_power": "    return band_power(read_calibrated({ch}, {gain}, {n}), {lo}, {hi})",
    "detrended_rms": "    return rms(detrend(read_calibrated({ch}, {gain}, {n})))",
    "channel_rms_ratio": (
        "    a = read_calibrated({ch_a}, {gain_a}, {n_a})\n"
        "    b = read_calibrated({ch_b}, {gain_b}, {n_b})\n"
        "    return rms(a) / rms(b)"
    ),
    "detrended_band_power": (
        "    x = detrend(read_calibrated({ch}, {gain}, {n}))\n"
        "    return band_power(x, {lo}, {hi})"
    ),
    "detrended_channel_ratio": (
        "    a = detrend(read_calibrated({ch_a}, {gain_a}, {n_a}))\n"
        "    b = detrend(read_calibrated({ch_b}, {gain_b}, {n_b}))\n"
        "    return rms(a) / rms(b)"
    ),
    "band_power_channel_ratio": (
        "    a = read_calibrated({ch_a}, {gain_a}, {n_a})\n"
        "    b = read_calibrated({ch_b}, {gain_b}, {n_b})\n"
        "    return band_power(a, {lo}, {hi}) / band_power(b, {lo}, {hi})"
    ),
}


class ReferenceBackend:
    name = "reference-oracle"

    def generate(self, messages, max_new_tokens=900, temperature=0.0, seed=None):
        prompt = "\n".join(m["content"] for m in messages)
        match = _TASK_LINE.search(prompt)
        if not match:
            return Completion("```python\ndef solve(rig):\n    return 0.0\n```", 1, 1)

        family, params = _index()[match.group(1).strip()]
        body = _BODIES[family].format(**params)
        code = f"def solve(rig):\n{CANONICAL_READ}\n{body}\n"
        text = f"```python\n{code}```"
        return Completion(text, max(1, len(prompt) // 4), max(1, len(text) // 4))
