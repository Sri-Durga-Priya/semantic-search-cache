# evaluate_bulk.py
import numpy as np
from embeddings.embedder import Embedder
from data.dataset_loader import load_dataset
from utils.preprocessing import clean_text

N_INDEXED = 3000        # same as your index size
PER_CATEGORY = 40       # 20 categories x 40 = 800 queries
MIN_CHARS = 40
SEED = 42

rng = np.random.default_rng(SEED)
documents, labels, label_names = load_dataset()
labels = np.array(labels)

# --- Build queries from documents that are NOT in the index ---
q_texts, q_labels = [], []
for cat in range(len(label_names)):
    cand = [i for i in range(N_INDEXED, len(documents))
            if labels[i] == cat and len(clean_text(documents[i])) >= MIN_CHARS]
    pick = rng.choice(cand, size=min(PER_CATEGORY, len(cand)), replace=False)
    for i in pick:
        q_texts.append(clean_text(documents[i])[:200])
        q_labels.append(cat)

q_labels = np.array(q_labels)
order = rng.permutation(len(q_texts))          # shuffle into a "stream"
q_texts = [q_texts[i] for i in order]
q_labels = q_labels[order]
print(f"{len(q_texts)} queries ready")

embedder = Embedder()
Q = embedder.model.encode(q_texts, batch_size=64,
                          normalize_embeddings=True, show_progress_bar=True)

group_of = np.array([name.split(".")[0] for name in label_names])

def replay(threshold):
    cache_vecs, cache_labels = [], []
    hits = exact_ok = group_ok = 0
    for v, lab in zip(Q, q_labels):
        if cache_vecs:
            sims = np.array(cache_vecs) @ v
            best = int(np.argmax(sims))
            if sims[best] >= threshold:
                hits += 1
                exact_ok += cache_labels[best] == lab
                group_ok += group_of[cache_labels[best]] == group_of[lab]
                continue
        cache_vecs.append(v)
        cache_labels.append(lab)
    n = len(Q)
    return hits, exact_ok, group_ok, n

print("\nthreshold | hit rate | exact-category acc | topic-group acc")
for t in np.arange(0.40, 0.91, 0.05):
    hits, ex, gr, n = replay(t)
    if hits == 0:
        print(f"  {t:.2f}    |  {hits/n:6.1%}  |         -          |       -")
    else:
        print(f"  {t:.2f}    |  {hits/n:6.1%}  |      {ex/hits:6.1%}        |     {gr/hits:6.1%}")