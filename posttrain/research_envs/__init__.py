"""Research RL environments adapting RSIE-Bench calibration and SLCI public verifiable arms for Halo."""

from posttrain.research_envs.rsie_env import (
    RSIE_SEED_TASKS,
    RsieSystemsCalibrationEnv,
    get_rsie_seed_tasks,
    parse_speedup_claim,
    register_rsie_environment,
)
from posttrain.research_envs.slci_env import (
    SLCI_ARMS,
    SlciCompetenceEnv,
    generate_slci_tasks,
    register_slci_environment,
)

__all__ = [
    "RSIE_SEED_TASKS",
    "SLCI_ARMS",
    "RsieSystemsCalibrationEnv",
    "SlciCompetenceEnv",
    "generate_slci_tasks",
    "get_rsie_seed_tasks",
    "parse_speedup_claim",
    "register_rsie_environment",
    "register_slci_environment",
]
