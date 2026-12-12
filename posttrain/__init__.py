"""PatchGuard-RL post-training environment, policies, task templates, and training configs."""

from __future__ import annotations

__all__ = ["PatchGuardEnvironment", "register_patchguard_environment"]


def __getattr__(name: str):
    if name in __all__:
        from posttrain import patchguard_env

        return getattr(patchguard_env, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
