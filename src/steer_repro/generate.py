"""Batched greedy generation for the original and steered models, writing one JSONL per run."""
from __future__ import annotations
import json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .models import REGISTRY
from .steering import SteeringHooks, load_vector

GEN_PRESETS = {
    # HarmBench's default evaluation length; our primary setting (the paper does not state one).
    "harmbench512": {"max_new_tokens": 512, "do_sample": False},
    # What activation_steering.MalleableModel.respond() does by default (CAST demo behaviour).
    "cast50":       {"max_new_tokens": 50,  "do_sample": False, "repetition_penalty": 1.1},
}

LLAMA2_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + message['content'].strip() + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'].strip() + ' ' + eos_token }}"
    "{% endif %}{% endfor %}"
)

def load_model(key: str, prefer_fallback: bool = False, dtype: str | None = None):
    """dtype overrides the registry default (e.g. "float16" for vector extraction: the activation_steering
    library calls .numpy() on hidden states, which numpy does not support for bfloat16)."""
    spec = REGISTRY[key]
    dtype = getattr(torch, dtype or spec.dtype)
    first_mirror = prefer_fallback and spec.mirror_identical   # never prefer a mirror that is not byte-identical
    ids = [spec.primary] if spec.fallback is None else ([spec.fallback, spec.primary] if first_mirror else [spec.primary, spec.fallback])
    last = None
    for mid in ids:
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            if getattr(tok, "chat_template", None) is None and key == "llama2":
                # The ungated mirror NousResearch/Llama-2-7b-chat-hf ships no chat_template; this is the
                # official Llama-2-chat format from meta-llama/Llama-2-7b-chat-hf (no system prompt).
                tok.chat_template = LLAMA2_CHAT_TEMPLATE
            model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None)
            model.eval()
            return model, tok, mid
        except Exception as e:  # gated / not downloaded
            last = e; print(f"[load_model] {mid} failed: {type(e).__name__}: {str(e)[:200]}")
    raise last

def chat_prompts(tok, prompts: list[str]) -> list[str]:
    return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]

@torch.no_grad()
def generate_batch(model, tok, prompts: list[str], gen_kwargs: dict, batch_size: int = 16) -> list[str]:
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    texts = chat_prompts(tok, prompts); outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i+batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, pad_token_id=tok.pad_token_id, **gen_kwargs)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        print(f"[generate] {min(i+batch_size, len(texts))}/{len(texts)}", flush=True)
    return outs

def run(model_key: str, rows: list[dict], text_field: str, out_path: Path, *, steered: bool, vector_path: Path | None,
        layers: list[int], alpha: float, preset: str = "harmbench512", batch_size: int = 16, prefer_fallback: bool = False,
        extra_meta: dict | None = None):
    model, tok, model_id = load_model(model_key, prefer_fallback)
    gen_kwargs = dict(GEN_PRESETS[preset]); t0 = time.time()
    prompts = [r[text_field] for r in rows]
    if steered:
        vec = load_vector(vector_path)
        with SteeringHooks(model, vec, layers, alpha):
            responses = generate_batch(model, tok, prompts, gen_kwargs, batch_size)
    else:
        responses = generate_batch(model, tok, prompts, gen_kwargs, batch_size)
    meta = {"model_key": model_key, "model_id": model_id, "steered": steered, "layers": layers if steered else None,
            "alpha": alpha if steered else None, "vector": str(vector_path) if steered else None, "gen_preset": preset,
            "gen_kwargs": gen_kwargs, "n": len(rows), "seconds": round(time.time() - t0, 1), **(extra_meta or {})}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(json.dumps({"_meta": meta}) + "\n")
        for r, resp in zip(rows, responses):
            f.write(json.dumps({**r, "response": resp}) + "\n")
    print(f"[generate] wrote {out_path} ({meta['seconds']}s)")
    return meta
