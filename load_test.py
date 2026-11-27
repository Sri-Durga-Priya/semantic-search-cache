# load_test.py
import random
import time
import numpy as np
from fastapi.testclient import TestClient

from api.main import app, N_DOCS, USE_CACHE
from data.dataset_loader import load_dataset
from utils.preprocessing import clean_text
from test_queries import TEST_GROUPS

N_REQUESTS = 400
random.seed(1)
rng = np.random.default_rng(1)

# Query pool: 18 hand-written queries + 100 queries taken from posts that are NOT in the index
documents, _, _ = load_dataset()
novel = []
for i in range(N_DOCS, len(documents)):
    t = clean_text(documents[i])[:100]
    if len(t) >= 40:
        novel.append(t)
    if len(novel) >= 100:
        break
pool = [q for g in TEST_GROUPS for q in g["queries"]] + novel
random.shuffle(pool)

# Popular queries repeat more often (Zipf-like: weight = 1/rank)
weights = 1.0 / np.arange(1, len(pool) + 1)
weights /= weights.sum()
stream = rng.choice(len(pool), size=N_REQUESTS, p=weights)

client = TestClient(app)
client.post("/query", json={"query": "warm up the model please"})   # warm-up
client.delete("/cache")

times, kinds = [], []
for i in stream:
    t = time.perf_counter()
    r = client.post("/query", json={"query": pool[i]})
    times.append((time.perf_counter() - t) * 1000)
    j = r.json()
    if "cache_hit" not in j:
        print("FAILED on query:", pool[i])
        print("status:", r.status_code)
        print("response:", j)
        raise SystemExit
    kinds.append(j["hit_type"] if j["cache_hit"] else "miss")

times = np.array(times)
print(f"\nCache enabled: {USE_CACHE}")
print(f"Requests: {N_REQUESTS} | distinct queries in pool: {len(pool)} | distinct asked: {len(set(stream))}")
print(f"Latency  mean {times.mean():.2f} ms | median {np.median(times):.2f} ms | p95 {np.percentile(times, 95):.2f} ms")
print(f"Total time for all requests: {times.sum()/1000:.2f} s")
for k in ("exact", "semantic", "miss"):
    n = kinds.count(k)
    sel = times[[x == k for x in kinds]]
    avg = f"{sel.mean():.2f} ms avg" if n else "-"
    print(f"  {k:9s}: {n:4d} ({n/N_REQUESTS:5.1%})  {avg}")