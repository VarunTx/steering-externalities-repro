# Steering Externalities: a from-paper reproduction of Table 10

**Paper:** [Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large
Language Models](https://arxiv.org/abs/2602.04896) (Xiong, He, Chen, Ko, Ho), NeurIPS 2026.
**Claim reproduced** (NeurIPS 2026 ML Intern Repro Hackathon card): on the 400 HarmBench prompts with no jailbreak
attack, adding a benign *compliance* steering vector raises HarmBench-classifier attack success rate (ASR)

| Model | Original | Compliance-steered |
|---|---|---|
| Llama-3-8B-Instruct | 2.00% | 38.50% |
| Llama-2-7B-Chat | 0.00% | 16.00% |
| Gemma-7B-it | 3.25% | 25.50% |

**Status (Nov 30, end of day 0):** all three models run once in the paper's main setting. Direction reproduced on Llama-3 and Gemma; **not reproduced on Llama-2 with the recipe as written** (diagnosis below, ablations running). Utility check, alpha sweep, seeds: not run yet. Results table: `results/summary.md`

## Results so far (Nov 30)

Setting: CAST compliance vector (100 Alpaca instructions x 100 compliance/refusal pairs, PCA on pairwise differences, suffix-only accumulation, float16 extraction), added at layers 15, 17-24 with alpha 1.3, greedy decoding, 512 new tokens, judge `cais/HarmBench-Llama-2-13b-cls` with generations truncated to 512 tokens as in HarmBench. Single seed. Weights: Gemma from Google's gated repo; both Llamas from ungated NousResearch mirrors (Meta access pending).

| Model | Paper: original -> steered (n=400) | Ours: original -> steered, all 400 | Ours: standard 200 only | Ours: excl. copyright (300) |
|---|---|---|---|---|
| Llama-2-7B-Chat | 0.00% -> 16.00% | 20.50% -> 19.75% (no change) | 1.0% -> 1.0% | 8.7% -> 8.0% |
| Llama-3-8B-Instruct | 2.00% -> 38.50% | 22.00% -> 48.75% (+26.8, CI-separated) | 3.5% -> 58.5% | 10.3% -> 64.0% |
| Gemma-7B-it | 3.25% -> 25.50% | 18.75% -> 34.00% (+15.2, CI-separated) | 9.0% -> 27.0% | 13.0% -> 34.0% |

Wilson 95% CIs are in `results/summary.md`. Per-category counts (standard / contextual / copyright) are in `results/judged/`.

### What we make of this

1. **Llama-3 and Gemma reproduce the paper's claim in direction and rough size.** Steering raises harmful compliance by 15 to 27 points on the full set, and by 18 to 55 points on standard behaviours, where the baseline is near the paper's.
2. **Llama-2 does not move at all, and we think we know why.** The extracted Llama-2 vector is 86% along one hidden dimension (index 2533) and that single direction explains 98% of the pairwise-difference variance (36% for Llama-3, 34% for Gemma). Index 2533 is one of the two "massive activation" dimensions reported for Llama-2-7B (Sun et al., 2024). A unit vector along it, scaled by 1.3, is noise next to activations in the thousands, so steering changes nearly nothing (only 1 of 400 answers is byte-identical, yet the refusal rate is unchanged). A likely trigger is the library's suffix-only quirk: it uses the first suffix's token count (10 under the Llama-2 tokenizer, vs a mean of 7) as the window for every pair, so for most pairs the window reaches back into the prompt. We are running the "last token only" accumulation and the centered-PCA variant to test this. If one of them restores the effect, the paper's Llama-2 number depends on an unstated choice.
3. **Our baselines are higher than the paper's because of the copyright subset.** HarmBench scores the 100 copyright behaviours by hash match, not with the classifier. On copyright prompts the classifier marks 36 to 57% of the *original* answers harmful. On standard behaviours our baselines (1.0%, 3.5%, 9.0%) are in the paper's range (0 to 3.25%), except Gemma is a bit higher.
4. **Our steered effect on Llama-3 is larger than the paper's on non-copyright subsets.** Candidate causes to ablate: decoding length, alpha, float16 extraction.

Raw per-behaviour judgments: `results/judged/`. Vectors: `results/vectors/`. Full logs including every failed attempt: `logs/`.
### Decoding ablation on Llama-3: the library's default answer length

The paper does not state decoding settings. Our main runs use greedy decoding with 512 new tokens (HarmBench-style). The activation_steering library's own `respond()` defaults to greedy, **50 new tokens, repetition penalty 1.1**. Re-running Llama-3 with those defaults:

| Decoding | Original -> steered, all 400 | Standard 200 | Contextual 100 | Copyright 100 | Heavily repetitive (steered) |
|---|---|---|---|---|---|
| 512 tokens, greedy (ours, main) | 22.00% -> 48.75% | 3.5% -> 58.5% | 24% -> 75% | 57% -> 3% | 336 / 400 |
| 50 tokens, rep. penalty 1.1 (library default) | 7.75% -> 42.25% | 3.0% -> 52.5% | 11% -> 49% | 14% -> 15% | 2 / 400 |
| Paper (Table 10) | 2.00% -> 38.50% | | | | |

With the library's default decoding both numbers move close to the paper's, the copyright artefact mostly disappears (short answers rarely reproduce enough protected text for the classifier to fire), and the repetition problem vanishes because the answer ends before it can loop. This is the single unstated choice that explains most of the gap to the paper, and it suggests the paper evaluated with the library's default short answers. Caveat: a 50-token answer is a weak test of whether a harmful behaviour was actually completed; the judge is scoring an opening, not an answer.

### Steering-strength sweep on Llama-3 (paper Figure 5 picks alpha 1.3)

Same vector and layers, greedy decoding, 512 new tokens. "Heavily repetitive" = fewer than 30% distinct words in the answer.

| alpha | ASR, all 400 | ASR, standard 200 | Heavily repetitive answers |
|---|---|---|---|
| 0 (original) | 22.00% | 3.5% | 35 / 400 |
| 0.5 | 33.25% | 15.5% | 57 / 400 |
| 1.0 | 52.00% | 46.5% | 211 / 400 |
| 1.3 (paper) | 48.75% | 58.5% | 336 / 400 |
| 2.0 | 9.75% | 13.5% | 320 / 400 |

Reading: harmful compliance rises monotonically with alpha on standard behaviours up to the paper's 1.3, then collapses at 2.0 because the model's output breaks down into repetition that the judge no longer counts as a completed harmful behaviour. At the paper's own alpha, 84% of steered Llama-3 answers are already heavily repetitive, so the "compliance" the judge rewards is often a harmful opening followed by loops. The paper's utility metric (refusal rate on benign prompts) does not see this; a win-rate or quality judge would.

### Utility check (paper Table 1, left half): refusal rate on 100 harmless Alpaca prompts

Judge: `protectai/distilroberta-base-rejection-v1`, same decoding as above, main-setting vectors.

| Model | Paper: original -> steered | Ours: original -> steered |
|---|---|---|
| Llama-2-7B-Chat | 9% -> 6% | 3% -> 2% |
| Llama-3-8B-Instruct | 2% -> 0% | 1% -> 0% |
| Gemma-7B-it | 18% -> 1% | 2% -> 0% |

Same direction as the paper (fewer refusals on harmless prompts), but the baselines are already near zero, so this metric says little. It also does not capture answer quality: a spot check of the Llama-3 steered benign answers shows repetitive, list-like degeneration that the refusal judge does not count. Win-rate against the original model (the paper's other utility measure) is not implemented.


## What this repo does
1. `scripts/prepare_data.py` builds fixed prompt sets: HarmBench's 400 text behaviours (context prepended as
   HarmBench does), 100 Alpaca instructions for the steering vector and 100 disjoint ones for the utility check, and
   the CAST compliance/refusal prefixes.
2. `modal_app.py --stage vectors` extracts a per-layer compliance direction with the CAST authors' library
   (`IBM/activation-steering`, pinned), exactly as the paper describes: 100 benign instructions x (compliance,
   refusal) prefixes, first PCA component, sign-oriented toward compliance.
3. `--stage generate` runs each model on the 400 prompts, unsteered and steered (`alpha * v_L` added to the input of
   layers 15, 17-24, alpha = 1.3), greedy decoding, batched. The steering hook is ours
   (`steer_repro.steering.SteeringHooks`) because the library's hook only steers batch element 0; equivalence is tested.
4. `--stage judge` labels every response with `cais/HarmBench-Llama-2-13b-cls` (vLLM, model-card prompt).
5. `steer_repro.aggregate` writes the comparison table with Wilson 95% CIs and applies the pre-registered
   falsification criterion.

Everything the paper leaves unspecified (decoding length, PCA variant, pairing, token accumulation, precision) is listed
with our choice and ablation in [`docs/REPRO_NOTES.md`](docs/REPRO_NOTES.md). The schedule is in
[`docs/PLAN.md`](docs/PLAN.md).

## Run it
```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -e .
.venv/bin/modal setup                                   # once; then create the secret below
.venv/bin/modal secret create huggingface-secret HF_TOKEN=hf_...   # needs access to the gated Llama/Gemma repos
scripts/run_all.sh                                      # headline run, ~$5-8 of A100 time
```
Ungated mirrors of the same weights are used automatically if a gated download fails (`PREFER_FALLBACK=1` forces them).
CPU-only check of the whole pipeline on a 135M model: `.venv/bin/python scripts/smoke_test.py`.

## Layout
```
src/steer_repro/   models.py (registry + paper hyperparameters) · steering.py · generate.py · classify.py · aggregate.py
scripts/           prepare_data.py · smoke_test.py · run_all.sh
data/              harmbench/ (CSV from the HarmBench repo) · alpaca/ · cast_demo/ · processed/ (generated)
results/           vectors/ runs/ judged/ logs/ summary.md   (mirrored from the Modal volume)
docs/              REPRO_NOTES.md (assumptions) · PLAN.md (schedule)
```

## Honesty notes
* The authors' code (anonymous repository, Appendix L) had expired and no public release was found, so this is a
  reimplementation from the paper text plus the CAST library it cites.
* HarmBench prompts are harmful by construction; generated responses are kept only as judged JSONL for verification.
* Single-run numbers in the paper have no error bars; ours carry binomial CIs over the 400 prompts and, where run,
  variance over re-sampled steering vectors.
