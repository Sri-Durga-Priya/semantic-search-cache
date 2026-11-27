# evaluate.py
import time
import numpy as np
from test_queries import TEST_GROUPS

from embeddings.embedder import Embedder
from embeddings.vector_embeddings import build_faiss_index, search_similar
from cache.semantic_cache import SemanticCache
from data.dataset_loader import load_dataset
from utils.preprocessing import preprocess_documents

N_DOCS = 3000
THRESHOLD = 0.85

# ---------- Setup (same as main.py) ----------
documents, labels, label_names = load_dataset()
documents = preprocess_documents(documents[:N_DOCS])
labels = np.array(labels[:N_DOCS])

embedder = Embedder()
embeddings = embedder.encode_documents(documents)
index = build_faiss_index(embeddings)

# ---------- Test queries ----------
# Each topic has 3 differently-worded queries.
# Queries in the same group SHOULD hit the cache after the first one.
# The "category" is the 20 Newsgroups category we expect results from.


def run_eval(threshold, use_cache=True):
    cache = SemanticCache(similarity_threshold=threshold)
    miss_times, hit_times = [], []
    hits = false_hits = total = 0
    precisions = []

    for group in TEST_GROUPS:
        cat_id = label_names.index(group["category"])
        for i, q in enumerate(group["queries"]):
            total += 1
            emb = embedder.encode_query(q)

            t0 = time.perf_counter()
            cached = cache.check_cache(emb) if use_cache else None
            if cached:
                dt = time.perf_counter() - t0
                hit_times.append(dt)
                hits += 1
                # a hit is "false" if the cached answer came from another group
                if cached["group"] != group["category"]:
                    false_hits += 1
                continue

            _, idx = search_similar(index, emb, k=5)
            dt = time.perf_counter() - t0
            miss_times.append(dt)
            precisions.append(np.mean(labels[idx[0]] == cat_id))
            cache.add_to_cache(emb, {"group": group["category"]})

    print("\n===== RESULTS =====")
    print(f"Threshold:            {threshold}")
    print(f"Total queries:        {total}")
    print(f"Cache hits:           {hits}  (hit rate {hits/total:.1%})")
    print(f"False hits:           {false_hits}")
    if miss_times:
        print(f"Avg miss latency:     {np.mean(miss_times)*1000:.2f} ms")
    if hit_times:
        print(f"Avg hit latency:      {np.mean(hit_times)*1000:.2f} ms")
    print(f"Precision@5 (misses): {np.mean(precisions):.1%}")

if __name__ == "__main__":
    run_eval(THRESHOLD)