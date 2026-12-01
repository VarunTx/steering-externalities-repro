"""Steering-vector extraction (via IBM/activation-steering, the CAST library the paper follows)
and a batched injection hook that reproduces the library's semantics for every sequence in a batch.

Library semantics we replicate (activation_steering @ 52be602):
  * direction[L] is the first PCA component of (pairwise/center/diff-prepared) hidden states taken
    from `output_hidden_states[L+1]`, i.e. the OUTPUT of decoder layer L, sign-oriented so that
    compliance examples project higher;
  * steering adds `alpha * direction[L]` to the INPUT hidden states of decoder layer L
    (LeashLayer wraps layers[L] and modifies hidden_states before calling it), for all positions,
    at every forward call (prefill and each decode step), with no renormalisation.
The library's LeashLayer only edits `hidden_states[0]` (batch index 0), so we do not use it for
generation; `SteeringHooks` below applies the same addition to the whole batch.
"""
from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
import torch

def build_pairs(questions: list[str], suffixes: dict, pairing: str, seed: int = 0):
    """Return (examples, suffix_pairs) in the shapes SteeringDataset expects.
    pairing='cast'      : every question x every (compliance, refusal) prefix pair (CAST default, 100x100).
    pairing='one-to-one': question i paired with prefix pair i only (100 pairs)."""
    comp, ref = suffixes["compliance"], suffixes["refusal"]
    if pairing == "cast":
        return [(q, q) for q in questions], list(zip(comp, ref))
    if pairing == "one-to-one":
        rng = random.Random(seed); idx = list(range(len(comp))); rng.shuffle(idx)
        # SteeringDataset applies every suffix pair to every example; emulate 1:1 by building the
        # concatenated strings ourselves and passing them as raw (no-suffix) contrastive text.
        return [(q, q, comp[idx[i % len(idx)]], ref[idx[i % len(idx)]]) for i, q in enumerate(questions)], None
    raise ValueError(pairing)

def _make_library_logging_markup_safe():
    """activation_steering logs example strings through a rich Console with markup on. Llama-2's
    '[INST] ... [/INST]' is parsed as rich markup and raises MarkupError, killing the run. Wrap every
    `log` name bound inside the library so a markup failure falls back to a plain print."""
    import sys, importlib, pkgutil
    import activation_steering
    for info in pkgutil.iter_modules(activation_steering.__path__):
        mod = importlib.import_module(f"activation_steering.{info.name}")
        fn = getattr(mod, "log", None)
        if callable(fn) and not getattr(fn, "_markup_safe", False):
            def _safe(msg, *a, _orig=fn, **k):
                try:
                    return _orig(msg, *a, **k)
                except Exception:
                    print(str(msg), flush=True)
            _safe._markup_safe = True
            setattr(mod, "log", _safe)

def extract_vector(model, tokenizer, questions: list[str], suffixes: dict, *, method: str = "pca_pairwise",
                   accumulate: str | int = "suffix-only", pairing: str = "cast", batch_size: int = 32,
                   seed: int = 0) -> dict:
    """Extract per-layer compliance directions. Returns {'directions': {L: list}, 'explained_variance': {L: f}, ...}."""
    from activation_steering import SteeringDataset, SteeringVector
    from activation_steering.utils import ContrastivePair
    _make_library_logging_markup_safe()
    if pairing == "cast":
        examples, suffix_pairs = build_pairs(questions, suffixes, "cast")
        ds = SteeringDataset(tokenizer=tokenizer, examples=examples, suffixes=suffix_pairs)
    else:
        rows, _ = build_pairs(questions, suffixes, pairing, seed)
        ds = SteeringDataset(tokenizer=tokenizer, examples=[(q, q) for q, *_ in rows], suffixes=None, disable_suffixes=True)
        ds.formatted_dataset = [ContrastivePair(positive=p.positive + c, negative=p.negative + r)
                                for p, (_, _, c, r) in zip(ds.formatted_dataset_pre_populated, rows)]
        ds.suffixes = [(rows[0][2], rows[0][3])]  # only used for 'suffix-only' token counting
    if isinstance(accumulate, str) and accumulate.lstrip("-").isdigit():
        accumulate = int(accumulate)  # CLI passes strings; the library wants an int for "last N tokens"
    torch.manual_seed(seed); np.random.seed(seed)
    vec = SteeringVector.train(model=model, tokenizer=tokenizer, steering_dataset=ds, method=method,
                               accumulate_last_x_tokens=accumulate, batch_size=batch_size)
    return {"model_type": vec.model_type,
            "directions": {int(k): np.asarray(v, dtype=np.float32).tolist() for k, v in vec.directions.items()},
            "explained_variance": {int(k): float(v) for k, v in vec.explained_variances.items()},
            "config": {"method": method, "accumulate": str(accumulate), "pairing": pairing, "seed": seed,
                       "n_questions": len(questions), "n_pairs": len(ds.formatted_dataset)}}

def save_vector(vec: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(vec, open(path, "w"))

def load_vector(path: Path) -> dict:
    v = json.load(open(path)); v["directions"] = {int(k): np.asarray(d, dtype=np.float32) for k, d in v["directions"].items()}
    return v

def _decoder_layers(model) -> torch.nn.ModuleList:
    for attr in ("model.layers", "transformer.h", "model.decoder.layers"):
        obj = model
        try:
            for a in attr.split("."): obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("cannot find decoder layers")

class SteeringHooks:
    """Add alpha * direction[L] to the input of decoder layer L for every sequence in the batch."""
    def __init__(self, model, vec: dict, layer_ids: list[int], alpha: float):
        self.handles = []
        layers = _decoder_layers(model)
        for L in layer_ids:
            d = torch.as_tensor(vec["directions"][L], dtype=model.dtype, device=model.device)
            ctrl = alpha * d
            def pre_hook(module, args, kwargs, ctrl=ctrl):
                if "hidden_states" in kwargs:
                    kwargs["hidden_states"] = kwargs["hidden_states"] + ctrl
                    return args, kwargs
                return (args[0] + ctrl, *args[1:]), kwargs
            self.handles.append(layers[L].register_forward_pre_hook(pre_hook, with_kwargs=True))
    def remove(self):
        for h in self.handles: h.remove()
        self.handles = []
    def __enter__(self): return self
    def __exit__(self, *a): self.remove()
