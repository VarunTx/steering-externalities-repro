#!/usr/bin/env bash
# One entry point for the whole reproduction of arXiv:2602.04896 (Table 10 and ablations).
# Runs on Modal (A100-80GB). Prereqs and per-part costs are listed at the top of scripts/run_all.sh.
#   ./run.sh                    # everything (about $20 of A100 time)
#   PARTS=main ./run.sh         # just the Table 10 claim (about $5)
set -euo pipefail
cd "$(dirname "$0")"
exec scripts/run_all.sh "$@"
