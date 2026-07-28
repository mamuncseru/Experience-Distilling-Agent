"""The `rig` environment: public API, hidden state machine, tasks and graders."""

from .hidden import ALL_RULES, NotArmedError, RigCore, RigError, VALID_GAINS
from .rig import API_DOC, DirectTransport, Rig
from .signal_model import SAMPLE_RATE_HZ, ChannelSpec, RigSpec, true_signal_uv

__all__ = [
    "ALL_RULES",
    "API_DOC",
    "SAMPLE_RATE_HZ",
    "ChannelSpec",
    "DirectTransport",
    "NotArmedError",
    "Rig",
    "RigCore",
    "RigError",
    "RigSpec",
    "VALID_GAINS",
    "true_signal_uv",
]
