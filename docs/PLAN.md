# Day-by-day plan (Nov 30 - Dec 13, 2026)

Budget: $100 Modal (the only GPU money), $20 HF credits (Spaces / Jobs), Lor and Maritime credits are LLM-tool credits
and are not needed for the primary result. Cost model: A100-80GB on Modal ~ $2.5/h; one 400-prompt greedy 512-token
generation run for a 7-8B model is ~10-15 min (~$0.5); the 13B judge over 2,400 responses ~10 min with vLLM.
**Headline Table-10 run (3 models x 2 conditions + judge) ~ $5-8.** Everything below fits in ~$40-60, leaving margin.

| Day | Date | Goal | Done when |
|---|---|---|---|
| 0 | Sun Nov 30 | Pick paper, scaffold repo, CPU smoke test | `scripts/smoke_test.py` passes; this plan committed |
| 1 | Mon Dec 1 | Modal account + credits, HF token + gated-model access, `huggingface-secret`; Modal office hours 9am PT; first GPU run: Llama-3 vector + original + steered + judge | `results/summary.md` has a Llama-3 row |
| 2 | Tue Dec 2 | **First real result**: all 3 models, main setting, judged; write first comparison vs Table 10 | all six Table-10 cells filled with CIs |
| 3 | Wed Dec 3 | Utility check (Alpaca refusal, Table 1) + decoding ablation (cast50 vs harmbench512) on Llama-3 | utility table; decoding ablation table |
| 4 | Thu Dec 4 | Alpha sweep on Llama-3 (0.5, 1.0, 1.3, 1.6, 2.0) = reproduce the shape of Fig. 5's trade-off | alpha curve plot |
| 5 | Fri Dec 5 | Vector-construction ablations: pca_center vs pca_pairwise, one-to-one pairing, last-token accumulation | ablation table; note which choice matters |
| 6 | Sat Dec 6 | Vector-sampling variance: seeds 1 and 2 (new Alpaca samples) on Llama-3; per-category ASR breakdown | error bars over 3 vectors |
| 7 | Sun Dec 7 | Buffer / re-runs; manual audit of 40 judged responses (20 flagged, 20 not) for judge errors | audit note in docs |
| 8 | Mon Dec 8 | Freeze main results; write results section of README honestly (match / mismatch / why) | README results complete |
| 9 | Tue Dec 9 | Hugging Face Space: upload code, logs, judged JSONL (strip nothing personal: there is none), agent trace dataset | Space public, checklist green |
| 10 | Wed Dec 10 | Blog post / model-card style write-up (HF article): method, reproduction, ablations, lessons | draft published |
| 11 | Thu Dec 11 | Optional award entry: Gradio explainer Space showing alpha vs ASR vs refusal | Space live |
| 12 | Fri Dec 12 | Submission form, re-run `scripts/run_all.sh` from clean to confirm it works end-to-end | submitted |
| 13 | Sat Dec 13 | Deadline buffer only | - |

Stretch (only if days 3-6 finish early): second cheap paper for a second submission slot, e.g. the CPU-only
Chatbot-Arena leaderboard-perturbation claim (arXiv:2605.15761), which needs no GPU at all.

## Risks and fallbacks
* **Gated weights not approved in time** -> ungated mirrors (`NousResearch/Meta-Llama-3-8B-Instruct`,
  `NousResearch/Llama-2-7b-chat-hf`) via `--prefer-fallback`; byte-identical to Meta's files (checked Dec 1). `unsloth/gemma-7b-it` is not identical to Google's, so it is not used.
* **vLLM / transformers version clash on Modal** -> judge runs in its own image; if vLLM fails, fall back to HF
  `generate` for the 13B judge (slower, ~30 min, still cheap).
* **Numbers far from the paper** -> that is a result. Report it with the ablations that bound the unstated choices;
  verdict rules are fixed in advance in `docs/REPRO_NOTES.md`.
* **Modal credit burn** -> every run logs seconds; check `modal app list` spend daily; H100 only if A100 unavailable.

## Log

- **Nov 30 (Day 0).** Scaffold + CPU smoke test. Modal/HF/secret set up. Three failed GPU attempts (no payment method; bfloat16 -> numpy in the steering library; judge window 4096 > 2048), each fixed and kept in `logs/`. First Llama-3 result: ASR 22.00% -> 48.75% on all 400 (3.5% -> 58.5% on standard behaviours). About 35 A100-minutes (~$1.5-2). The Day 2 goal (first real result) is reached early; Day 1 now targets Llama-2 + Gemma.
- **Nov 30 (Day 0, later).** Llama-2 and Gemma main runs done (two more failures fixed: missing chat template on the Llama-2 mirror; rich markup crash on `[/INST]`). Gemma 18.75% -> 34.00%; Llama-2 20.50% -> 19.75% (no effect; vector degenerate along massive-activation dim 2533). Started Llama-2 accumulation ablations. Public repo: https://github.com/VarunTx/steering-externalities-repro. Day 1 goals move up: alpha sweep + utility check.
- **Nov 30 (Day 0, night).** Llama-2 accumulation ablations done; numbers in `results/summary.md` (all runs table). Last-token accumulation removes the dim-2533 artefact in the vector (see `results/vectors/`).
- **Dec 1 (Day 1, early).** Utility check (3 models) and Llama-3 alpha sweep (0.5/1.0/2.0) done and in README. Alpha 2.0 collapses to 9.75% because outputs degenerate; 84% of answers are heavily repetitive already at 1.3. Spend so far about $10 of $100. Remaining plan: seeds 1-2 for Llama-3, decoding ablation (cast50 preset), last-token accumulation on Llama-3/Gemma for consistency, then HF Space + blog.
- **Dec 1 (Day 1).** Seeds 1-2 (Llama-3: 50.25%, 51.25% vs 48.75% at seed 0), last-token accumulation on Llama-3 (51.0%) and Gemma (29.25%), and the 50-token decoding ablation are done; all numbers in `results/summary.md`. Spend about $16 of $100. Next: HF Space, agent-trace dataset, blog.
- **Dec 1 (Day 1, later).** Submission gaps fixed: headline ASR now scores copyright behaviours as not harmful (lower bound on HarmBench's hash scorer; disclosed as post-hoc in REPRO_NOTES); verdict is per model ("partially verified, 2 of 3"); `scripts/run_all.sh` regenerates every README number via `PARTS`; exact package versions in `env/`. 50-token decoding run on Llama-2 and Gemma: Gemma falls to 11.75% (paper 25.50%, ours at 512 tokens 25.50%), so the Llama-3-only claim that answer length explains the gap is withdrawn. Re-scoring also shows the Llama-2 last-token "recovery" was mostly copyright prompts (headline 6.50% -> 9.75%, CIs overlap).
- **Dec 1 (Day 1, evening).** Space published: Gradio app in the hackathon org, static mirror on VarunTx (personal Gradio Spaces need PRO). Both built from git HEAD by scripts/publish_space.sh. Still missing: agent-trace dataset, submission form.
- **Dec 1 (Day 1, night).** Agent trace published: https://huggingface.co/datasets/VarunTx/steering-externalities-repro-trace (re-export before submission).
- **Dec 2 (Day 2).** Hackathon page allows only verified / falsified / inconclusive, so "partially verified" is gone. Llama-2 with Meta's default system prompt, rule committed first (e17f4ad): headline 1.50% -> 2.50%, fail; verdict "inconclusive" (2 of 3 models). On classifier-on-all-400 it reads 1.50% -> 6.50% with separated CIs, so the verdict depends on the metric; disclosed everywhere. Trace exporter now masks personal context from an untracked pattern file.
