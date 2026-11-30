#!/usr/bin/env bash
# End-to-end reproduction of Table 10 (benchmark-only columns) of arXiv:2602.04896.
# Prereqs: `modal setup` done, a Modal secret `huggingface-secret` holding HF_TOKEN, and access to the
# gated Llama/Gemma repos (or pass PREFER_FALLBACK=1 to use the ungated NousResearch mirrors for Llama).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MODELS=${MODELS:-llama3,llama2,gemma}
FALLBACK=${PREFER_FALLBACK:+--prefer-fallback}
mkdir -p logs results
LOG=logs/run_all_$(date +%Y%m%d_%H%M%S).log
{
  echo "== prepare data";            $PY scripts/prepare_data.py
  echo "== vectors + generate + judge (main setting: alpha 1.3, layers 15,17-24, greedy 512 tokens)"
  $PY -m modal run modal_app.py --stage all --models "$MODELS" $FALLBACK
  echo "== utility check (Alpaca refusal rate, Table 1)"
  $PY -m modal run modal_app.py --stage utility --models "$MODELS" $FALLBACK
  echo "== aggregate";               $PY -m steer_repro.aggregate results/judged results/summary.md
} 2>&1 | tee "$LOG"
echo "log: $LOG"
