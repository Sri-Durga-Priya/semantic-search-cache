# profile_latency.py
import glob, time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from embeddings.embedder import Embedder
from embeddings.vector_embeddings import build_faiss_index, search_similar
from test_queries import TEST_GROUPS

# Reuse the document embeddings saved by threshold_overlap.py
files = glob.glob("doc_embeddings_*.npy")
if not files:
    raise SystemExit("Run threshold_overlap.py first so it saves doc_embeddings_*.npy")

t0 = time.perf_counter()
doc_emb = np.load(files[0])
t_load = time.perf_counter() - t0
t0 = time.perf_counter()
index = build_faiss_index(doc_emb)
t_build = time.perf_counter() - t0
print(f"Loaded {doc_emb.shape[0]} doc embeddings from disk: {t_load*1000:.0f} ms")
print(f"Built FAISS index: {t_build*1000:.0f} ms")

embedder = Embedder()
queries = [q for g in TEST_GROUPS for q in g["queries"]]

def bench(fn, reps=200, warmup=20):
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
    print(f"{name:42s} median {med:8.3f} ms | p95 {p95:8.3f} ms")

q = queries[0]
qv = embedder.encode_query(q)
qv_n = qv / np.linalg.norm(qv)

print("\n--- Per-step latency ---")
report("1. encode query (MiniLM)", lambda: embedder.encode_query(q), reps=100, warmup=10)
report("2. FAISS search, k=5", lambda: search_similar(index, qv, k=5))

for size in (100, 1000, 5000):
    cache = np.random.randn(size, doc_emb.shape[1]).astype("float32")
    cache /= np.linalg.norm(cache, axis=1, keepdims=True)
    cache_list = list(cache)
    report(f"3a. cache check, sklearn, {size} entries",
           lambda: cosine_similarity([qv], cache_list)[0].argmax())
    report(f"3b. cache check, numpy matmul, {size} entries",
           lambda: (cache @ qv_n).argmax())

print("\n--- End-to-end (what a user waits for) ---")
cache = np.random.randn(1000, doc_emb.shape[1]).astype("float32")
cache /= np.linalg.norm(cache, axis=1, keepdims=True)
cache_list = list(cache)

def miss_path():
    v = embedder.encode_query(q)
    cosine_similarity([v], cache_list)[0].argmax()   # check cache (miss)
    search_similar(index, v, k=5)                    # then search

def hit_path():
    v = embedder.encode_query(q)
    cosine_similarity([v], cache_list)[0].argmax()   # check cache (hit) -> return

def no_cache_path():
    v = embedder.encode_query(q)
    search_similar(index, v, k=5)

report("miss  (encode + cache check + search)", miss_path, reps=100, warmup=10)
report("hit   (encode + cache check)", hit_path, reps=100, warmup=10)
report("no cache at all (encode + search)", no_cache_path, reps=100, warmup=10)