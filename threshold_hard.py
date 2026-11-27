# threshold_hard.py
import numpy as np
from embeddings.embedder import Embedder
from test_queries import TEST_GROUPS

embedder = Embedder()

def emb(q):
    v = embedder.encode_query(q)
    return v / np.linalg.norm(v)

# Pairs that look similar but need DIFFERENT answers. These must NOT hit.


neg = np.array([float(emb(a) @ emb(b)) for a, b in HARD_NEGATIVES])

print("\n--- Hard negatives (must NOT hit) ---")
for (a, b), s in sorted(zip(HARD_NEGATIVES, neg), key=lambda x: -x[1]):
    print(f"{s:.3f} | {a}  <->  {b}")

# Reuse the reworded (should-hit) pairs from the earlier test
vecs, groups = [], []
for g in TEST_GROUPS:
    for q in g["queries"]:
        vecs.append(emb(q)); groups.append(g["category"])
E = np.array(vecs); S = E @ E.T
pos = np.array([S[i, j] for i in range(len(groups))
                for j in range(i + 1, len(groups)) if groups[i] == groups[j]])

print(f"\nHighest hard-negative similarity: {neg.max():.3f}")
print(f"Lowest  reworded similarity:      {pos.min():.3f}")

print("\n--- Threshold sweep ---")
print("threshold | hit rate (reworded) | false-hit rate (hard negatives)")
for t in np.arange(0.50, 0.91, 0.05):
    print(f"  {t:.2f}    |       {(pos >= t).mean():6.1%}        |        {(neg >= t).mean():6.1%}")