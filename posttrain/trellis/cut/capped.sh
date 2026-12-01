#!/usr/bin/env bash
# SPDX-License-Identifier: FSL-1.1-ALv2
# Run a command with nice priority and a hard host-RAM ceiling (default 20G).
set -euo pipefail
LIMIT="${INKLING_MEMORY_CAP:-20G}"
exec systemd-run --user --scope --quiet -p "MemoryMax=${LIMIT}" -p MemorySwapMax=0 -- nice -n 10 "$@"
