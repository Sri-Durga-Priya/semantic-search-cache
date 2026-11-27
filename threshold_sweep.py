# threshold_sweep.py
import numpy as np
from embeddings.embedder import Embedder
from test_queries import TEST_GROUPS

embedder = Embedder()

# Embed every query and remember which group it belongs to
vecs, groups = [], []
for g in TEST_GROUPS:
    for q in g["queries"]:
        v = embedder.encode_query(q)
        vecs.append(v / np.linalg.norm(v))   # unit length -> dot product = cosine
        groups.append(g["category"])

E = np.array(vecs)
S = E @ E.T                                  # all pairwise cosine similarities

same, diff = [], []
n = len(groups)
for i in range(n):
    for j in range(i + 1, n):
        (same if groups[i] == groups[j] else diff).append(S[i, j])
same, diff = np.array(same), np.array(diff)

print("\n--- Similarity statistics ---")
print(f"Same-topic pairs      ({len(same)}): min {same.min():.3f} | mean {same.mean():.3f} | max {same.max():.3f}")
print(f"Different-topic pairs ({len(diff)}): min {diff.min():.3f} | mean {diff.mean():.3f} | max {diff.max():.3f}")

print("\n--- Threshold sweep ---")
print("threshold | would-hit (same topic) | false-hit (diff topic)")
for t in np.arange(0.40, 0.91, 0.05):
    hit = (same >= t).mean()
    false = (diff >= t).mean()
    print(f"  {t:.2f}    |        {hit:6.1%}          |       {false:6.1%}")