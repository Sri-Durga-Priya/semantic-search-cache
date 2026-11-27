# api/main.py
import os
import pickle
import time
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from embeddings.embedder import Embedder
from embeddings.vector_embeddings import build_faiss_index, search_similar
from clustering.cluster_model import ClusterModel
from cache.semantic_cache_v2 import SemanticCacheV2
from data.dataset_loader import load_dataset
from utils.preprocessing import preprocess_documents

# ---------- Settings ----------
N_DOCS = 3000          # must match the doc_embeddings_<N>.npy file you already saved
THRESHOLD = 0.70       # chosen from the measured similarity distributions
CAPACITY = 1000        # max cached queries; least recently used is evicted when full
USE_CACHE = os.getenv("USE_CACHE", "1") == "1"
EMB_FILE = f"doc_embeddings_{N_DOCS}.npy"
CLUSTER_FILE = f"cluster_model_{N_DOCS}.pkl"

app = FastAPI(title="Semantic Search with Cache")


class QueryRequest(BaseModel):
    query: str


# ---------- Startup (runs once) ----------
print("Loading dataset...")
documents, labels, label_names = load_dataset()
raw_documents = documents[:N_DOCS]                  # original text, kept for display
documents = preprocess_documents(raw_documents)     # cleaned text, used for embeddings


def snippet(text, n=300):
    return " ".join(text.split())[:n]

embedder = Embedder()

# Embeddings: load from disk if saved, otherwise compute once and save
if os.path.exists(EMB_FILE):
    embeddings = np.load(EMB_FILE)
else:
    embeddings = embedder.encode_documents(documents)
    np.save(EMB_FILE, embeddings)

faiss_index = build_faiss_index(embeddings)

# Clustering: load the whole trained model, otherwise train once and save it
if os.path.exists(CLUSTER_FILE):
    with open(CLUSTER_FILE, "rb") as f:
        cluster_model = pickle.load(f)
else:
    cluster_model = ClusterModel(num_clusters=20)
    cluster_model.fit(embeddings)
    with open(CLUSTER_FILE, "wb") as f:
        pickle.dump(cluster_model, f)

cache = SemanticCacheV2(similarity_threshold=THRESHOLD, capacity=CAPACITY,
                        dim=embeddings.shape[1])
stats = {"exact_hits": 0, "semantic_hits": 0, "misses": 0}


def _hit_response(query_text, hit, hit_type, t0):
    stored = hit["result"]
    return {
        "query": query_text,
        "cache_hit": True,
        "hit_type": hit_type,
        "matched_query": hit["matched_query"],
        "match_similarity": round(hit["similarity_score"], 4),
        "result": stored["result"],
        "dominant_cluster": stored["dominant_cluster"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


# ---------- Endpoints ----------
@app.post("/query")
def query_endpoint(request: QueryRequest):
    t0 = time.perf_counter()
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        # 1. Exact repeat of an earlier query: no encoding needed
        if USE_CACHE:
            hit = cache.check_exact(query_text)
            if hit:
                stats["exact_hits"] += 1
                return _hit_response(query_text, hit, "exact", t0)

        # 2. Similar (reworded) query: compare embeddings
        query_emb = embedder.encode_query(query_text)
        if USE_CACHE:
            hit = cache.check(query_emb)
            if hit:
                stats["semantic_hits"] += 1
                return _hit_response(query_text, hit, "semantic", t0)

        # 3. Cache miss: search the FAISS index
        stats["misses"] += 1
        distances, indices = search_similar(faiss_index, query_emb, k=5)
        top_docs = [snippet(raw_documents[i]) for i in indices[0]]
        retrieval_score = float(np.mean(distances[0]))   # inner product: higher = better

        membership = cluster_model.predict_query_membership(query_emb)
        dominant_cluster = cluster_model.get_dominant_cluster(membership)

        stored = {"result": top_docs, "retrieval_score": retrieval_score,
                  "dominant_cluster": dominant_cluster}
        if USE_CACHE:
            cache.add(query_text, query_emb, stored)

        return {
            "query": query_text,
            "cache_hit": False,
            "hit_type": None,
            "matched_query": query_text,
            "retrieval_score": round(retrieval_score, 4),
            "result": top_docs,
            "dominant_cluster": dominant_cluster,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/cache/stats")
def cache_stats():
    hits = stats["exact_hits"] + stats["semantic_hits"]
    total = hits + stats["misses"]
    return {
        "total_entries": cache.get_cache_size(),
        "exact_hits": stats["exact_hits"],
        "semantic_hits": stats["semantic_hits"],
        "miss_count": stats["misses"],
        "hit_rate": round(hits / total, 3) if total else 0,
    }


@app.delete("/cache")
def flush_cache():
    cache.clear()
    for k in stats:
        stats[k] = 0
    return {"message": "Cache cleared successfully"}


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)