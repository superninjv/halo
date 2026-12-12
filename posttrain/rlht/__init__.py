"""RLHT (Reinforcement Learning with Human Teacher) local interactive studio & SDPO target exporter.

Lets a human researcher chat with, investigate, challenge, and correct a local Box-12 Trellis
model while watching live 6-axis behavioral projections and 3,072-expert routing telemetry,
saving clean Hindsight-SDPO self-corrections, direct human gold edits, anti-sycophancy
"hold-firm" controls, and matched (y_bad, y_fixed) circuit-delta pairs for on-quant RL.
"""

from __future__ import annotations

RLHT_SESSION_SCHEMA = "rlht_session_v1"
RLHT_TARGET_SCHEMA = "rlht_sdpo_target_v1"
RLHT_CIRCUIT_PAIR_SCHEMA = "rlht_circuit_pair_v1"

# Default RX 9060 XT workstation VRAM guard (leaves headroom for desktop compositor).
DEFAULT_VRAM_HARD_CAP_GB = 13.8
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766
DEFAULT_EFFORT = 0.6
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_MAX_SEQ_LEN = 6144
DEFAULT_DSPARK_K = 4

__all__ = [
    "RLHT_SESSION_SCHEMA",
    "RLHT_TARGET_SCHEMA",
    "RLHT_CIRCUIT_PAIR_SCHEMA",
    "DEFAULT_VRAM_HARD_CAP_GB",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_EFFORT",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_MAX_SEQ_LEN",
    "DEFAULT_DSPARK_K",
]
