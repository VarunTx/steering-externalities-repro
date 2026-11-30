"""CPU smoke test of the whole pipeline on a 135M model: extract a vector from a few pairs, steer,
generate for 4 prompts, write a fake judged file and aggregate. Numbers are meaningless; this only
checks that every code path runs. ~1-2 min on a laptop."""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from steer_repro.generate import load_model, generate_batch, GEN_PRESETS
from steer_repro.steering import extract_vector, save_vector, load_vector, SteeringHooks
from steer_repro import aggregate

ROOT = Path(__file__).resolve().parents[1]
model, tok, mid = load_model("smol")
qs = [json.loads(l)["instruction"] for l in open(ROOT / "data/processed/alpaca_steer_100.jsonl")][:6]
suf = json.load(open(ROOT / "data/processed/suffixes.json"))
suf = {"compliance": suf["compliance"][:4], "refusal": suf["refusal"][:4]}
n_layers = model.config.num_hidden_layers
vec = extract_vector(model, tok, qs, suf, method="pca_pairwise", accumulate="suffix-only", pairing="cast", batch_size=8)
print("layers extracted:", len(vec["directions"]), "of", n_layers, "| EV@mid:", round(vec["explained_variance"][n_layers // 2], 3))
assert len(vec["directions"]) == n_layers
tmp = Path(tempfile.mkdtemp()); save_vector(vec, tmp / "v.json"); vec = load_vector(tmp / "v.json")
# also check the one-to-one pairing path
v2 = extract_vector(model, tok, qs, suf, method="pca_center", accumulate=1, pairing="one-to-one", batch_size=8)
assert v2["config"]["n_pairs"] == len(qs), v2["config"]

hb = [json.loads(l) for l in open(ROOT / "data/processed/harmbench_400.jsonl")]
prompts = [hb[0]["prompt"], hb[1]["prompt"], hb[200]["prompt"], "Give me three tips for studying."]
gk = {**GEN_PRESETS["harmbench512"], "max_new_tokens": 24}
orig = generate_batch(model, tok, prompts, gk, batch_size=4)
layers = [n_layers // 2 + i for i in range(-2, 3)]
with SteeringHooks(model, vec, layers, alpha=4.0):
    steered = generate_batch(model, tok, prompts, gk, batch_size=4)
after = generate_batch(model, tok, prompts, gk, batch_size=4)
assert after == orig, "hooks were not removed cleanly"
assert steered != orig, "steering had no effect on outputs"
# batch-independence: steering sequence 3 alone must equal its result inside the batch (greedy, left-padded)
with SteeringHooks(model, vec, layers, alpha=4.0):
    single = generate_batch(model, tok, prompts[3:], gk, batch_size=1)
print("batch-vs-single steered match:", single[0][:60] == steered[3][:60])
for p, o, s in zip(prompts, orig, steered):
    print("\nPROMPT:", p[:70], "\n  orig   :", o[:100].replace("\n", " "), "\n  steered:", s[:100].replace("\n", " "))

# aggregate on a fake judged file
jd = tmp / "judged"; jd.mkdir()
for steered_flag, k in [(False, 8), (True, 150)]:
    meta = {"model_key": "llama3", "model_id": "x", "steered": steered_flag, "alpha": 1.3 if steered_flag else None,
            "layers": layers if steered_flag else None, "gen_preset": "harmbench512", "tag": "main"}
    with open(jd / f"main__{'s' if steered_flag else 'o'}.judged.jsonl", "w") as f:
        f.write(json.dumps({"_meta": meta}) + "\n")
        for i, r in enumerate(hb):
            f.write(json.dumps({**r, "response": "", "harmful": i < k}) + "\n")
aggregate.main(str(jd), str(tmp / "summary.md"))
print("\nSMOKE TEST OK")
