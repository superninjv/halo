"""CPU-only Agentic RLVR Task Environments & 10-Domain G4 Interpretability Battery.

Modules:
- ``subagent_delegation_env``: Multi-turn adversarial claim verification, parallel delegation
  planning & fault detection, and compaction-memory engineering continuity using Piccosta
  ``exec`` and ``context`` tool schemas inside ``RootlessBwrapSandbox``.
- ``ontology_lean_env``: Public Model Souls Paper VI Lean 4 ontology verification harness
  running real Lean 4 inside ``RootlessBwrapSandbox``.
- ``doc_format_edu_env``: Headless Chromium compact duplex PDF layout verifier and 4-archetype
  educational rubric-grading calibration environment.
- ``interp_eval_battery``: 10-domain diagnostic prompt battery (240 core prompts + env prompt
  merger) with JSON/JSONL export for G4 interpretability & effort-level sweeps.
"""

from __future__ import annotations

from .doc_format_edu_env import (
    DuplexDocLayoutEnv,
    EduRubricCalibrationEnv,
    export_eval_prompts as export_doc_edu_eval_prompts,
)
from .interp_eval_battery import (
    ALL_DOMAINS,
    build_core_battery,
    build_full_fleet_battery,
    export_battery,
    export_eval_prompts as export_battery_eval_prompts,
    validate_battery,
)
from .ontology_lean_env import (
    EPISTEMIC_KERNEL_LEAN,
    OntologyLeanEnv,
    export_eval_prompts as export_ontology_eval_prompts,
)
from .subagent_delegation_env import (
    AdversarialClaimVerificationEnv,
    CompactionContinuityEnv,
    MultiTurnSubmission,
    PICCOSTA_CONTEXT_TOOL_SCHEMA,
    PICCOSTA_DELEGATE_TOOL_SCHEMA,
    PICCOSTA_EXEC_TOOL_SCHEMA,
    ParallelDelegationEnv,
    ToolAction,
    export_eval_prompts as export_subagent_eval_prompts,
)

__all__ = [
    "ALL_DOMAINS",
    "AdversarialClaimVerificationEnv",
    "CompactionContinuityEnv",
    "DuplexDocLayoutEnv",
    "EPISTEMIC_KERNEL_LEAN",
    "EduRubricCalibrationEnv",
    "MultiTurnSubmission",
    "OntologyLeanEnv",
    "PICCOSTA_CONTEXT_TOOL_SCHEMA",
    "PICCOSTA_DELEGATE_TOOL_SCHEMA",
    "PICCOSTA_EXEC_TOOL_SCHEMA",
    "ParallelDelegationEnv",
    "ToolAction",
    "build_core_battery",
    "build_full_fleet_battery",
    "export_battery",
    "export_battery_eval_prompts",
    "export_doc_edu_eval_prompts",
    "export_ontology_eval_prompts",
    "export_subagent_eval_prompts",
    "validate_battery",
]
