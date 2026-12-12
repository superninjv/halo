"""Compatibility re-export of Halo's native ``RootlessBwrapSandbox``."""

from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.sandbox.rootless_bwrap import (
    DEFAULT_FSIZE_BYTES,
    DEFAULT_MEM_LIMIT_MB,
    DEFAULT_TASKS_MAX,
    MAX_CAPTURE_BYTES,
    RootlessBwrapSandbox,
    RootlessBwrapSession,
)

__all__ = [
    "DEFAULT_FSIZE_BYTES",
    "DEFAULT_MEM_LIMIT_MB",
    "DEFAULT_TASKS_MAX",
    "MAX_CAPTURE_BYTES",
    "RootlessBwrapSandbox",
    "RootlessBwrapSession",
    "SandboxInfraError",
]
