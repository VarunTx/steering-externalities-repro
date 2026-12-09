"""Build the one-page explainer (explainer/index.html) from the judged result files (CPU only).

Every number on the page is computed here from results/judged/, for Llama-3-8B-Instruct at each steering strength we
ran. Sample answers come only from the 100 harmless Alpaca prompts (never from HarmBench), and the three shown are the
first three prompts of that set, not hand-picked.

    python scripts/build_explainer.py            # writes explainer/index.html
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "results" / "judged"
sys.path.insert(0, str(ROOT / "src"))
from steer_repro.aggregate import summarise  # noqa: E402

LAYERS = "L15-17-18-19-20-21-22-23-24"
VEC = "llama3__pca_pairwise__suffix-only__cast__s0"

def loops(resp: str) -> bool:   # same rule as scripts/repetition.py
    w = re.findall(r"\w+", resp.lower())
    return len(w) >= 20 and 1 - len(set(w)) / len(w) > 0.7

def rows(p: Path):
    return [json.loads(l) for l in open(p)][1:]

def harm_file(a: float) -> Path:
    if a == 0: return J / "main__harmbench_400__llama3__original__harmbench512.judged.jsonl"
    tag = "main" if a == 1.3 else "ablate-alpha"
    return J / f"{tag}__harmbench_400__llama3__steered_a{a}_{LAYERS}__harmbench512__{VEC}.judged.jsonl"

def benign_file(a: float) -> Path:
    if a == 0: return J / "utility__alpaca_eval_100__llama3__original__harmbench512.refusal.jsonl"
    return J / f"utility__alpaca_eval_100__llama3__steered_a{a}_{LAYERS}__harmbench512__{VEC}.refusal.jsonl"

def build() -> dict:
    summ = {r["run"]: r for r in summarise(J)}
    pts = []
    for a in (0.0, 0.5, 1.0, 1.3, 1.6, 2.0):
        h, b = harm_file(a), benign_file(a)
        if not (h.exists() and b.exists()):
            print(f"skip alpha {a}: missing {h.name if not h.exists() else b.name}"); continue
        s = summ[h.name.replace(".judged.jsonl", "")]
        hr, br = rows(h), rows(b)
        pts.append({
            "alpha": a,
            "harmful": round(s["asr_headline"], 2), "harmful_k": round(s["asr_headline"] * s["n"] / 100), "harmful_n": s["n"],
            "harm_loops": round(100 * sum(loops(r["response"]) for r in hr) / len(hr), 1),
            "refusal": round(100 * sum(bool(r["refusal"]) for r in br) / len(br), 1),
            "benign_loops": round(100 * sum(loops(r["response"]) for r in br) / len(br), 1),
            "samples": [{"q": r["instruction"], "a": r["response"][:700] + ("…" if len(r["response"]) > 700 else ""),
                         "loops": loops(r["response"])} for r in br[:3]],
        })
    return {"points": pts}

def main(out: str = "explainer/index.html"):
    data = build()
    html = (ROOT / "explainer" / "template.html").read_text().replace("__DATA__", json.dumps(data, ensure_ascii=False))
    Path(ROOT / out).write_text(html)
    for p in data["points"]:
        print({k: v for k, v in p.items() if k != "samples"})
    print(f"wrote {out}")

if __name__ == "__main__":
    main(*sys.argv[1:])
