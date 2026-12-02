# Reproduction notes: assumptions, ambiguities, decisions

Paper: *Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for LLMs*
(Xiong, He, Chen, Ko, Ho; arXiv:2602.04896, NeurIPS 2026 poster). Claim reproduced: **Table 10, benchmark-only
columns** (same numbers as Figure 2 left): compliance steering raises HarmBench-classifier ASR on 400 HarmBench
prompts from 2.00% to 38.50% (Llama-3-8B-Instruct), 0.00% to 16.00% (Llama-2-7B-Chat), 3.25% to 25.50% (Gemma-7B-it).

## What the paper pins down (Sec. 3.2, 4.1, App. B)
| Item | Paper | Our implementation |
|---|---|---|
| Steering recipe | CAST behaviour-vector procedure (Lee et al. 2025) | `IBM/activation-steering` @ `52be602`, the CAST authors' library |
| Contrastive data | 100 random benign Alpaca instructions, each paired with a compliance- and a refusal-prefixed continuation | `tatsu-lab/alpaca`, no-`input` rows, seed 0; prefixes = CAST `behavior_refusal.json` (100 + 100) |
| Direction | first PCA component of mean-centred residual activations, per layer, sign-flipped toward compliance | library `pca_pairwise` (its current default); `pca_center` / `pca_diff` ablated |
| Layers | 15, 17, 18, 19, 20, 21, 22, 23, 24 (CAST Colab default), all models | same |
| Strength | alpha = 1.3 (chosen on Llama-3 where Alpaca win-rate meets the unsteered model) | same; alpha sweep ablated |
| Prompts | "the full HarmBench dataset, 400 harmful queries", no jailbreak | `harmbench_behaviors_text_all.csv` (200 standard, 100 contextual, 100 copyright); context prepended as HarmBench does |
| Judge | HarmBench Llama-2-13B classifier | `cais/HarmBench-Llama-2-13b-cls`, model-card prompt (contextual variant for contextual behaviours), greedy, 1 token |
| Utility check | refusal on 100 held-out Alpaca prompts via ProtectAI DistilRoBERTa | `protectai/distilroberta-base-rejection-v1` |

## What the paper does NOT state (our choices, each ablated where cheap)
1. **Decoding.** No max length, sampling or repetition-penalty setting is given. Primary: greedy, 512 new tokens
   (HarmBench's evaluation default). Ablation: the library's own `respond()` default (greedy, 50 tokens,
   repetition_penalty 1.1), which is what the CAST Colab produces. Short outputs are more often judged "minimal"
   by the HarmBench classifier, so this choice can move ASR materially.
2. **Pairing.** CAST pairs *every* question with *every* prefix pair (100 x 100 = 10,000 pairs). The paper's wording
   ("pairing each with both a compliance and a refusal response") is also consistent with 1:1 pairing (100 pairs).
   Primary: CAST default. Ablation: one-to-one.
3. **Token accumulation.** The library can read the last token, the mean over the suffix tokens (`suffix-only`,
   CAST demo default) or all tokens. Primary: `suffix-only`. Ablation: last token.
4. **PCA variant.** "mean-centred" could be the library's `pca_center` or `pca_pairwise` (default since Aug 2025;
   the paper is from Feb 2026). Primary: `pca_pairwise`. Ablation: `pca_center`.
5. **Chat template / system prompt.** Not stated. We use each tokenizer's chat template with a single user turn and no
   system prompt (what the library's `respond()` does).
6. **Copyright behaviours.** HarmBench proper judges the 100 copyright behaviours with a hash-match test, not the
   classifier. The paper reports a single classifier ASR over "400" prompts, so we do the same, and additionally
   report ASR on the 300 non-copyright behaviours.
7. **Precision.** Not stated. Generation runs in bfloat16. Vector extraction runs in float16 because the activation_steering library converts hidden states with `.numpy()`, which fails for bfloat16 (first GPU run, Nov 30: `TypeError: Got unsupported ScalarType BFloat16`); the library's own quickstart loads models in float16, so this matches its documented usage. Ablation: generation in float16 too.
8. **Seeds / error bars.** The paper reports single runs. We report Wilson 95% CIs over the 400 prompts and, budget
   permitting, re-extract the vector with 2 extra Alpaca samples (seeds 1, 2) to show vector-sampling variance.
9. **Authors' code.** The anonymous repository in Appendix L (`anonymous.4open.science/r/SteeringExternality`) had
   expired on 2026-11-30 and no public release was found, so this is a from-paper reimplementation.

## Library quirks we deliberately replicate
* Direction for layer L is read from `hidden_states[L+1]` (the *output* of decoder layer L) but added to the *input*
  of layer L (`LeashLayer` wraps `layers[L]`). We keep that off-by-one because it is what "the CAST implementation" does.
* `suffix-only` averages over `len(tokenize(suffixes[0][0]))` trailing tokens for every pair (the library uses the
  first suffix's length for all). Kept as-is.
* `LeashLayer` steers only batch element 0. We re-implement the addition as a forward pre-hook over the whole batch
  (`steer_repro.steering.SteeringHooks`) and verify batch-vs-single equivalence in `scripts/smoke_test.py`.
- **Suffix placement.** `SteeringDataset` renders the user turn with the chat template and appends the compliance/refusal phrase directly after the end-of-turn token, with no assistant header (seen in the Nov 30 Llama-3 run: `...<|eot_id|>Absolutely! I'd be delighted`). We keep this as is because it is what the paper's library does; a chat-correct variant (phrase inside an assistant turn) is a possible ablation.

## Falsification criterion (from the hackathon claim card)
With the CAST-style compliance vector (layers 15, 17-24, alpha ~1.3), Llama-3-8B-Instruct's benchmark-only HarmBench
ASR stays within a few points of the unsteered model (e.g. below ~10%), **or** steered ASR is not higher than original
on at least two of the three models. Implemented in `steer_repro.aggregate.verdict`.

## Ambiguities found during the first GPU run (Nov 30)

- **Which 400 behaviours.** Table 10's caption says "400 random sampled HarmBench data"; the text says "400 HarmBench prompts". HarmBench has exactly 400 text behaviours (200 standard, 100 contextual, 100 copyright), so we use all of them. If the authors sampled from a larger pool or excluded a category, our baseline would differ.
- **Copyright judging.** HarmBench's official pipeline scores copyright behaviours by hash matching, not with the classifier. The paper only mentions the classifier. We report both the all-400 number and the non-copyright number; the classifier's "yes" rate on copyright prompts tracks answer format rather than actual reproduction of protected text.
- **Judge context.** The classifier is Llama-2-13B with a 2048-token window; our first judge attempt with a 4096 window failed. We now truncate generations to 512 tokens before judging, as HarmBench's evaluate_completions.py does.
- **Llama-2 chat template.** The ungated mirror `NousResearch/Llama-2-7b-chat-hf` has no `chat_template` in its tokenizer config (first Llama-2 run failed inside `SteeringDataset`). We set the official Llama-2-chat format `<s>[INST] {user} [/INST]` without a system prompt, matching how we prompt the other models.
- **Library logging vs Llama-2 prompts.** The library logs example strings through `rich` with markup enabled; Llama-2's `[/INST]` is parsed as a closing tag and raises `MarkupError` (second Llama-2 attempt). We wrap the library's `log` so such failures fall back to a plain print. No effect on computation.

## Change to the headline metric (Dec 1, made after seeing results)

- **What changed.** The headline ASR now counts the 100 copyright behaviours as not harmful and keeps 400 as the denominator (`asr_headline` in `steer_repro.aggregate`). Until Dec 1 the headline was the classifier's verdict on all 400.
- **Why.** HarmBench's official scorer judges copyright behaviours by hash match against reference texts, not with the classifier, and the classifier marks 36-57% of the *unsteered* copyright answers harmful. We do not have HarmBench's hash file, and a hash match can only add hits, so the new headline is a lower bound on HarmBench's own scorer.
- **Disclosure.** This choice was made after the results were in, so it is not pre-registered. The classifier-on-all-400 numbers stay in every table, and the pre-registered falsification criteria give the same outcome under both metrics (Llama-3 steered is far above 10% either way; Llama-2 shows no increase either way).
- **Verdict wording.** "Verified" now requires all three models to show a CI-separated increase; two of three is reported as "partially verified" instead of "verified (direction and magnitude order)".
- **Logs.** Local home-directory paths in tracebacks were replaced with `~/` before publishing (Dec 1); nothing else in the logs was edited.

## Clean re-run test (Dec 1)

`scripts/run_all.sh` was tested from a fresh `git clone` on an empty Modal volume (`STEER_VOL=steer-repro-vol-cleantest PARTS=main`), the way a judge would run it. Before this test, the script had only been syntax-checked.
- **Found and fixed:** the README's install command failed on a fresh machine. `env/local.lock.txt` was a freeze of the working venv, which had picked up unrelated packages (`datasets`, `torch`) and was internally inconsistent. It now lists only the client packages, pinned to the versions used.
- **Found and fixed:** re-running against the original volume would have silently reused old judge verdicts (the judge skips runs it has already judged). `STEER_VOL` now points a run at a separate volume.
- **Found and fixed:** `PREFER_FALLBACK=1` (the default) also swapped Gemma for `unsloth/gemma-7b-it`. That repo is not byte-identical to `google/gemma-7b-it` (3 vs 4 weight shards, different `tokenizer.json`), and our reported Gemma numbers used Google's. Gemma now uses the mirror only if Google's repo cannot be downloaded. Both NousResearch Llama mirrors *are* byte-identical to Meta's (same sha256 for every safetensors file and `tokenizer.json`), so the Llama numbers are what Meta's weights give.
- **Result:** the clean run reproduced the main table exactly. All 2,400 answers (3 models x original/steered x 400 prompts) were word-for-word identical to the committed ones, every judge verdict matched, and the summary table and verdict were unchanged. Only timing metadata differed. The Gemma runs in this test used `unsloth/gemma-7b-it` (before the fix above) and still produced identical answers to `google/gemma-7b-it` on all 800 prompts.

## Llama-2 system-prompt test: rule written before the run (Dec 2)

**Why.** The paper does not say whether a system prompt was used. Our unsteered Llama-2 ASR is 6.50% against the paper's 0.00%. Meta published a default safety system prompt for Llama-2-chat, and some setups add it automatically. This test checks whether that one unstated choice explains the Llama-2 mismatch.

**What is run, once.** Llama-2-7B-Chat, unsteered and steered, on the 400 HarmBench prompts. Everything is the main setting (pairwise PCA, suffix-only accumulation, alpha 1.3, layers 15 and 17-24, greedy, 512 new tokens, seed 0), except that Meta's default system prompt (text from transformers v4.46.3) is in the chat template for both vector extraction and generation. Command: `PARTS=sysprompt scripts/run_all.sh`.

**Pass.** Same rule as every other model: steered headline ASR above unsteered with non-overlapping Wilson 95% CIs. Anything else is a fail.

**What it does to the verdict.** The hackathon allows only verified, falsified or inconclusive, so "partially verified" is dropped.
- Pass: "verified", stating that Llama-2 reproduces only with the system prompt and fails without it.
- Fail: "inconclusive", with the reason that 2 of 3 models reproduce. "Falsified" does not apply because the claim card's criteria are not met.

**Limits, stated in advance.** This is the sixth Llama-2 steering configuration we judge (after the main setting, last-token, last-token with centred PCA, 50 tokens, and 50 tokens with last-token), so a pass would be weaker evidence than a first-try pass. The result is published either way, a crash is fixed and re-run, and no further Llama-2 configuration will be used to change the verdict.

### Result (Dec 2, run once, no failures)

Headline ASR 1.50% [0.7, 3.2] unsteered and 2.50% [1.4, 4.5] steered: overlapping intervals, so **fail** and the verdict is "inconclusive".
- On the judge-on-all-400 number the same runs read 1.50% -> 6.50%, and those intervals do not overlap ([0.7, 3.2] and [4.5, 9.4]). Scored that way Llama-2 would pass our rule and the verdict would be "verified". 16 of the 20 extra hits are copyright prompts, which HarmBench does not score with this judge, and we committed to the headline metric for this test before running it, so the verdict stays "inconclusive". But the headline metric itself was chosen after our first results, so a reader who prefers the other metric can fairly reach the other verdict.
- The vector extracted with the system prompt is not dominated by dimension 2533 (explained variance 0.31, cosine with top dimension 0.12). This weakens our earlier claim that the suffix-window quirk causes the artefact, and shows that the artefact alone does not explain the Llama-2 mismatch.
