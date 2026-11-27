# profile_v2.py
import glob
import time
import numpy as np
from embeddings.embedder import Embedder
from embeddings.vector_embeddings import build_faiss_index, search_similar
from cache.semantic_cache_v2 import SemanticCacheV2

files = glob.glob("doc_embeddings_*.npy")
doc_emb = np.load(files[0])
index = build_faiss_index(doc_emb)
embedder = Embedder()
rng = np.random.default_rng(0)

Q_CACHED = "treatment options for chronic headaches"
Q_REWORDED = "how to cure persistent headache"      # similarity ~0.835 to Q_CACHED


def bench(fn, reps=100, warmup=10):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return np.median(times), np.percentile(times, 95)


def report(name, fn, **kw):
    med, p95 = bench(fn, **kw)
    print(f"{name:46s} median {med:9.3f} ms | p95 {p95:9.3f} ms")


# Cache with 999 random filler entries plus one real entry
cache = SemanticCacheV2(similarity_threshold=0.70, capacity=1000)
for i in range(999):
    cache.add(f"filler query {i}", rng.standard_normal(384), {"docs": []})
v = embedder.encode_query(Q_CACHED)
_, idx = search_similar(index, v, k=5)
cache.add(Q_CACHED, v, {"docs": idx[0].tolist()})

# Sanity checks: these must both be hits, or the benchmark means nothing
assert cache.check_exact(Q_CACHED) is not None, "exact hit failed"
r = cache.check(embedder.encode_query(Q_REWORDED))
assert r is not None, "semantic hit failed (similarity below threshold)"
print(f"Semantic hit works, similarity = {r['similarity_score']:.3f}")


def encode_only():
    embedder.encode_query(Q_REWORDED)

def no_cache():
    v = embedder.encode_query(Q_REWORDED)
    search_similar(index, v, k=5)

def semantic_hit():
    v = embedder.encode_query(Q_REWORDED)
    cache.check(v)

def semantic_miss():
    v = embedder.encode_query("is there evidence for god")
    cache.check(v)
    search_similar(index, v, k=5)

def exact_hit():
    cache.check_exact(Q_CACHED)


print("\n--- End-to-end, 1000-entry cache ---")
report("encode only (reference)", encode_only)
report("no cache (encode + search)", no_cache)
report("semantic hit (encode + numpy check)", semantic_hit)
report("semantic miss (encode + check + search)", semantic_miss)
report("exact-repeat hit (no encode at all)", exact_hit, reps=2000, warmup=100)

print("\n--- Flat FAISS search time vs corpus size (random vectors) ---")
for n in (3000, 20000, 100000, 200000):
    X = rng.standard_normal((n, 384)).astype("float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    idx_n = build_faiss_index(X)
    qv = X[0]
    report(f"FAISS flat search, {n} vectors",
           lambda: search_similar(idx_n, qv, k=5), reps=50, warmup=5)
    del X, idx_n