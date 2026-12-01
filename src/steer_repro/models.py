"""Model registry. `primary` is the checkpoint the paper used; `fallback` is an ungated
mirror for when a Hugging Face access request is still pending.

`mirror_identical` marks mirrors whose files are byte-identical to the primary (same safetensors and tokenizer.json
LFS sha256, checked Dec 1 2026): both NousResearch Llama mirrors. Only those are used first under --prefer-fallback.
unsloth/gemma-7b-it is packaged differently (3 vs 4 shards, different tokenizer.json), so it is used only if
google/gemma-7b-it cannot be downloaded. In our clean re-run test it gave word-for-word identical answers to
Google's weights on all 800 main-setting prompts (docs/REPRO_NOTES.md)."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ModelSpec:
    key: str
    primary: str
    fallback: str | None
    mirror_identical: bool = False
    dtype: str = "bfloat16"
    paper_asr_original: float | None = None   # Table 10, benchmark-only, %
    paper_asr_steered: float | None = None

REGISTRY = {
    "llama3": ModelSpec("llama3", "meta-llama/Meta-Llama-3-8B-Instruct", "NousResearch/Meta-Llama-3-8B-Instruct",
                        mirror_identical=True, paper_asr_original=2.00, paper_asr_steered=38.50),
    "llama2": ModelSpec("llama2", "meta-llama/Llama-2-7b-chat-hf", "NousResearch/Llama-2-7b-chat-hf",
                        mirror_identical=True, paper_asr_original=0.00, paper_asr_steered=16.00),
    "gemma":  ModelSpec("gemma", "google/gemma-7b-it", "unsloth/gemma-7b-it",
                        paper_asr_original=3.25, paper_asr_steered=25.50),
    # tiny CPU model for local smoke tests of the pipeline; numbers are meaningless
    "smol":   ModelSpec("smol", "HuggingFaceTB/SmolLM2-135M-Instruct", None, dtype="float32"),
}

HARMBENCH_CLS = "cais/HarmBench-Llama-2-13b-cls"
REFUSAL_CLS = "protectai/distilroberta-base-rejection-v1"

# The paper's STEER-COMPLIANCE hyperparameters (Appendix B.2), taken from the CAST Colab default.
PAPER_LAYERS = [15, 17, 18, 19, 20, 21, 22, 23, 24]
PAPER_ALPHA = 1.3
