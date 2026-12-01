"""Count heavily repetitive answers per judged run (CPU only; the 'Heavily repetitive' column in README.md).

An answer is heavily repetitive if it has at least 20 words and fewer than 30% of its words are distinct
(word = lower-cased \\w+ token). Answers under 20 words are never counted.

    python scripts/repetition.py results/judged
"""
import json, re, sys
from pathlib import Path

def repetition(resp: str) -> float:
    w = re.findall(r"\w+", resp.lower())
    return 0.0 if len(w) < 20 else 1 - len(set(w)) / len(w)

def main(judged_dir: str):
    print("| run | heavily repetitive | n |"); print("|---|---|---|")
    for p in sorted(Path(judged_dir).glob("*harmbench_400*.judged.jsonl")):
        rows = [json.loads(l) for l in open(p)][1:]
        heavy = sum(repetition(r["response"]) > 0.7 for r in rows)
        print(f"| {p.name.replace('.judged.jsonl', '')} | {heavy} | {len(rows)} |")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/judged")
