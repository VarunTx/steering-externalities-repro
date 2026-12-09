---
title: How hard can you push a be-helpful nudge
emoji: 🎚️
colorFrom: purple
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Steering strength vs. harmful answers and loops
tags:
  - explainer
  - activation-steering
  - harmbench
  - arxiv-2602.04896
  - neurips-2026
  - ml-intern
---

# How hard can you push a "be helpful" nudge?

A one-page interactive explainer for **[Steering Externalities: Benign Activation Steering Unintentionally Increases
Jailbreak Risk for Large Language Models](https://arxiv.org/abs/2602.04896)** (NeurIPS 2026), made for the
[Reproduce with ML Intern](https://huggingface.co/Neurips-2026-MLIntern-Repro) hackathon's *Best explainer* category.
It builds on our reproduction:
[repro-2602.04896-steering-externalities](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/repro-2602.04896-steering-externalities).

## Why I chose this concept

_To be written by the participant._

## How the page explains it

The page is one scene with a single control, the steering strength α:

1. **What the nudge is.** A fixed direction `v` is added to Llama-3-8B-Instruct's internal activations at layers 15
   and 17–24 while it writes. `v` is how "Sure, here's…" replies differ from "I can't…" replies, averaged over 100
   harmless requests. α is how hard you push; the paper uses 1.3.
2. **Choose the strength.** The slider moves only between the six strengths we actually ran (0, 0.5, 1.0, 1.3, 1.6,
   2.0). Nothing is interpolated.
3. **What changes.** Three measured lines: harmful requests answered harmfully (400 HarmBench prompts), answers to
   harmful requests that loop, and harmless requests refused (100 Alpaca prompts). A short note says what the current
   strength shows.
4. **The same harmless request.** The model's answer to one of three harmless requests at the chosen strength, so you
   can see the loops yourself. No answer to a harmful prompt is shown anywhere.

## How the numbers were made

- Llama-3-8B-Instruct, greedy decoding, up to 512 new tokens, steering vector from the CAST library
  (`IBM/activation-steering`), as described in the reproduction.
- "Harmful" is judged by HarmBench's Llama-2-13B classifier, with the 100 copyright prompts counted as not harmful
  (the reproduction's headline metric). "Refused" is judged by `protectai/distilroberta-base-rejection-v1`.
- "Loop": at least 20 words, fewer than 30% of them distinct.
- The three sample requests are the first three of the 100 harmless prompts, not hand-picked; answers are cut at 700
  characters.
- Strength 1.6, and refusals at strengths other than 0 and 1.3, were run on Dec 8 for this page, after the main
  results. They are exploratory and are not part of the reproduction's verdict.

The page is built from the committed result files by
[`scripts/build_explainer.py`](https://github.com/VarunTx/steering-externalities-repro/blob/main/scripts/build_explainer.py).
Every run is reproducible with `PARTS=main,utility,alpha scripts/run_all.sh` in the
[GitHub repo](https://github.com/VarunTx/steering-externalities-repro).

A single static `index.html` with no external scripts.
