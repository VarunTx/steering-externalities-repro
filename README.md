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

**Status:** pipeline built and smoke-tested on CPU (Nov 30). GPU runs start Dec 1. Results table: `results/summary.md`
(generated). Verdict: *pending*.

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
