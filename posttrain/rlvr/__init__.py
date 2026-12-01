"""Dual-use RLVR environment suite for synHalo1 (100% public) and transformerTesting (corpus-parameterized).

All environments here are standalone (zero imports from ``halo/`` so ``test_import_layering.py`` stays clean),
parameterized by explicit dataset/corpus paths so the exact same verifiers work on public competition data
and on local internal corpora, and ship with planted-control tracers before any training score is trusted.
"""

from .common import (
    ControlCase,
    ControlReport,
    DecontamIndex,
    GradeOutcome,
    SandboxRun,
    SandboxRunner,
    TaskSpec,
    verify_controls,
)

__all__ = [
    "ControlCase",
    "ControlReport",
    "DecontamIndex",
    "GradeOutcome",
    "SandboxRun",
    "SandboxRunner",
    "TaskSpec",
    "verify_controls",
]
