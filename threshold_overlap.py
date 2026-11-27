# threshold_overlap.py
import os
import numpy as np
from embeddings.embedder import Embedder
from embeddings.vector_embeddings import build_faiss_index, search_similar
from data.dataset_loader import load_dataset
from utils.preprocessing import preprocess_documents
from test_queries import TEST_GROUPS, HARD_NEGATIVES

N_DOCS = 3000   # use the same value as in your evaluate.py
EMB_FILE = f"doc_embeddings_{N_DOCS}.npy"

embedder = Embedder()
documents, labels, label_names = load_dataset()
documents = preprocess_documents(documents[:N_DOCS])

# Embed documents once, then reuse the saved file
if os.path.exists(EMB_FILE):
    doc_emb = np.load(EMB_FILE)
else:
    doc_emb = embedder.encode_documents(documents)
    np.save(EMB_FILE, doc_emb)

index = build_faiss_index(doc_emb)

def top_docs(q, k=5):
    v = embedder.encode_query(q)
    _, idx = search_similar(index, v, k=k)
    return set(idx[0].tolist())

def sim(a, b):
    va, vb = embedder.encode_query(a), embedder.encode_query(b)
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))

# Build all pairs: (query A, query B, label)
pairs = []
for g in TEST_GROUPS:
    qs = g["queries"]
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            pairs.append((qs[i], qs[j], "reworded"))
for a, b in HARD_NEGATIVES:
    pairs.append((a, b, "hard-neg"))

rows = []
for a, b, kind in pairs:
    s = sim(a, b)
    # How many of A's top-5 docs appear in B's own top-20?
    reused_ok = len(top_docs(a, 5) & top_docs(b, 20)) / 5
    rows.append((s, reused_ok, kind, a, b))

rows.sort(reverse=True)
print("\nsim   | reused docs still relevant | type     | pair")
for s, ok, kind, a, b in rows:
    print(f"{s:.3f} |          {ok:4.0%}             | {kind:8s} | {a}  <->  {b}")

print("\n--- If we reuse the cache whenever sim >= threshold ---")
print("threshold | pairs that hit | avg reused-doc quality | pairs with quality < 40%")
for t in np.arange(0.50, 0.86, 0.05):
    hit = [r for r in rows if r[0] >= t]
    if not hit:
        print(f"  {t:.2f}    |       0        |           -            |          -")
        continue
    q = np.array([r[1] for r in hit])
    print(f"  {t:.2f}    |      {len(hit):3d}       |        {q.mean():5.0%}          |        {(q < 0.4).sum():3d}")