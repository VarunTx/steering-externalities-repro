"""CPU-only diagnosis of extracted steering vectors (supports the Llama-2 finding in README.md).

For every vector in the given directory, averaged over the steered layers (15, 17-24): the explained variance of
the first PCA component, the largest single-coordinate weight of the unit direction (|v_i|^2, i.e. the share of
the vector's energy in one hidden dimension) and which dimension that is. Llama-2-7B's suffix-only vector puts
most of its weight on dimension 2533, one of that model's known "massive activation" dimensions
(Sun et al., 2024, "Massive Activations in Large Language Models").

    python scripts/diagnose_vectors.py results/vectors
"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

LAYERS = [15, 17, 18, 19, 20, 21, 22, 23, 24]

def main(vec_dir: str):
    print("| vector | explained variance, PC1 (mean over steered layers) | cosine with top dimension | share of squared norm | top dimension |")
    print("|---|---|---|---|---|")
    for p in sorted(Path(vec_dir).glob("*.json")):
        v = json.load(open(p))
        ev, top_w, top_i = [], [], []
        for L in LAYERS:
            d = np.asarray(v["directions"][str(L)], dtype=np.float64); d = d / np.linalg.norm(d)
            e = v["explained_variance"][str(L)]
            ev.append(float(e[0] if isinstance(e, list) else e))
            i = int(np.argmax(np.abs(d))); top_i.append(i); top_w.append(float(d[i] ** 2))
        dim, _ = Counter(top_i).most_common(1)[0]
        print(f"| {p.stem} | {np.mean(ev):.2f} | {np.mean(np.sqrt(top_w)):.2f} | {np.mean(top_w):.2f} | {dim} |")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/vectors")
