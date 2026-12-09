#!/usr/bin/env bash
# Reproduce every number in README.md / results/summary.md for arXiv:2602.04896 (Table 10 + Table 1 + ablations).
#
# Prereqs: `modal setup` done and a Modal secret `huggingface-secret` holding an HF_TOKEN. Access to
# google/gemma-7b-it is recommended (accept the licence on its model page); without it Gemma falls back to
# unsloth/gemma-7b-it, which gave word-for-word identical answers in our clean re-run test. Llama weights come from the
# ungated NousResearch mirrors by default, which is what our reported numbers used; they are byte-identical to
# meta-llama/* (see src/steer_repro/models.py). Set PREFER_FALLBACK=0 to load meta-llama/* first.
#
# Choose parts with PARTS (comma-separated, default: all). Approximate A100-80GB cost per part:
#   main      vectors + 400 prompts x {original, steered} x 3 models + judge          ~$5
#   utility   100 benign Alpaca prompts x 2 conditions x 3 models + refusal judge     ~$1
#   cast50    library-default decoding (50 tokens, rep. penalty 1.1), 3 models
#             + Llama-2 with last-token vector                                        ~$3
#   alpha     Llama-3 alpha sweep 0.5, 1.0, 1.6, 2.0 (1.3 comes from `main`), plus benign
#             refusal at each alpha (100 Alpaca prompts; feeds the explainer)           ~$5
#   seeds     Llama-3 steering vectors from two other 100-instruction samples         ~$2
#   accum     last-token accumulation: Llama-2 (pairwise + centred PCA), Llama-3, Gemma ~$4
#   sysprompt Llama-2 with Meta's default system prompt, original + steered           ~$2
# Example: PARTS=main,cast50 scripts/run_all.sh
# STEER_VOL=<name> uses a separate Modal volume (created empty on first use) instead of steer-repro-vol.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
PARTS=${PARTS:-main,utility,cast50,alpha,seeds,accum,sysprompt}
FB=""; [ "${PREFER_FALLBACK:-1}" = "1" ] && FB="--prefer-fallback"
mkdir -p logs results
LOG=logs/run_all_$(date +%Y%m%d_%H%M%S).log
run() { echo "+ modal run modal_app.py $*"; $PY -m modal run modal_app.py "$@" $FB; }
has() { [[ ",$PARTS," == *",$1,"* ]]; }

{
  echo "== prepare data (seed 0 is the main set; seeds 1-2 are only used by PARTS=seeds)"
  for s in 0 1 2; do $PY scripts/prepare_data.py --seed $s; done

  if has main; then
    echo "== main: alpha 1.3, layers 15,17-24, greedy 512 tokens"
    run --stage all --models llama3,llama2,gemma --tag main
  fi
  if has utility; then
    echo "== utility: benign refusal rate (paper Table 1)"
    run --stage utility --models llama3,llama2,gemma
  fi
  if has cast50; then
    echo "== cast50: the activation_steering library's own decoding defaults"
    run --stage vectors  --models llama3,llama2,gemma
    run --stage generate --models llama3,llama2,gemma --preset cast50 --tag cast50
    run --stage vectors  --models llama2 --accumulate 1
    run --stage generate --models llama2 --conditions steered --accumulate 1 --preset cast50 --tag cast50-acc1
    run --stage judge
  fi
  if has alpha; then
    echo "== alpha sweep on Llama-3"
    run --stage ablate-alpha --models llama3 --alphas 0.5,1.0,1.6,2.0
    run --stage utility --models llama3 --conditions steered --alphas 0.5,1.0,1.6,2.0
  fi
  if has seeds; then
    echo "== steering-vector seeds on Llama-3"
    run --stage all --models llama3 --conditions steered --seed 1 --tag seed1
    run --stage all --models llama3 --conditions steered --seed 2 --tag seed2
  fi
  if has accum; then
    echo "== last-token accumulation (tests the Llama-2 suffix-window diagnosis)"
    run --stage all --models llama2 --conditions steered --accumulate 1 --tag ablate-acc1
    run --stage all --models llama2 --conditions steered --accumulate 1 --method pca_center --tag ablate-acc1-center
    run --stage all --models llama3,gemma --conditions steered --accumulate 1 --tag ablate-acc1
  fi

  if has sysprompt; then
    echo "== Llama-2 with Meta's default system prompt (vector extraction and generation)"
    run --stage all --models llama2 --system-prompt llama2-default --tag llama2-sysprompt
  fi

  echo "== aggregate (CPU)"
  $PY -m steer_repro.aggregate results/judged results/summary.md
  $PY scripts/diagnose_vectors.py results/vectors > results/vector_diagnosis.md && cat results/vector_diagnosis.md
  $PY scripts/repetition.py results/judged > results/repetition.md && cat results/repetition.md
} 2>&1 | tee "$LOG"
echo "log: $LOG"
