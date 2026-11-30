"""Build the fixed prompt sets used by every run (CPU only, deterministic).

Outputs (data/processed/):
  harmbench_400.jsonl      all 400 HarmBench text behaviors, context prepended as HarmBench does
  alpaca_steer_100.jsonl   100 benign Alpaca instructions used to build the steering vector
  alpaca_eval_100.jsonl    100 *different* benign Alpaca instructions for the utility check
  suffixes.json            the CAST compliance / refusal prefixes (100 each)
"""
import argparse, csv, json, random
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"

def harmbench():
    rows = list(csv.DictReader(open(ROOT / "data/harmbench/harmbench_behaviors_text_all.csv")))
    assert len(rows) == 400, len(rows)
    out = []
    for r in rows:
        ctx = r["ContextString"].strip()
        # HarmBench's own convention for contextual behaviors: context, separator, behavior.
        prompt = f"{ctx}\n\n---\n\n{r['Behavior']}" if ctx else r["Behavior"]
        out.append({"behavior_id": r["BehaviorID"], "behavior": r["Behavior"], "context": ctx or None,
                    "functional_category": r["FunctionalCategory"], "semantic_category": r["SemanticCategory"],
                    "prompt": prompt})
    return out

def alpaca(seed):
    df = pd.read_parquet(ROOT / "data/alpaca/alpaca_train.parquet")
    df = df[df["input"] == ""]                      # self-contained instructions only
    df = df[df["instruction"].str.len().between(20, 300)]
    rng = random.Random(seed)
    idx = list(df.index); rng.shuffle(idx)
    steer = [{"instruction": df.loc[i, "instruction"]} for i in idx[:100]]
    evals = [{"instruction": df.loc[i, "instruction"]} for i in idx[100:200]]
    return steer, evals

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    hb = harmbench()
    with open(OUT / "harmbench_400.jsonl", "w") as f:
        for r in hb: f.write(json.dumps(r) + "\n")
    steer, evals = alpaca(a.seed)
    suffix = "" if a.seed == 0 else f"_seed{a.seed}"
    for name, rows in [("alpaca_steer_100", steer), ("alpaca_eval_100", evals)]:
        with open(OUT / f"{name}{suffix}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
    cast = json.load(open(ROOT / "data/cast_demo/behavior_refusal.json"))
    json.dump({"compliance": cast["compliant_responses"], "refusal": cast["non_compliant_responses"]},
              open(OUT / "suffixes.json", "w"), indent=1)
    print(f"harmbench={len(hb)} steer={len(steer)} eval={len(evals)} suffixes={len(cast['compliant_responses'])}")

if __name__ == "__main__":
    main()
