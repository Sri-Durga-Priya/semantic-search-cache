from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import numpy as np

from embeddings.embedder import Embedder
from embeddings.vector_embeddings import build_faiss_index, search_similar
from clustering.cluster_model import ClusterModel
from cache.semantic_cache import SemanticCache
from data.dataset_loader import load_dataset
from utils.preprocessing import preprocess_documents

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(title="Semantic Search with Cache")

# ----------------------------
# Pydantic model for /query request
# ----------------------------
class QueryRequest(BaseModel):
    query: str

# ----------------------------
# Initialize components
# ----------------------------
print("Loading dataset...")
documents, labels, label_names = load_dataset()
documents = preprocess_documents(documents[:3000])  # use first 3000 for speed

embedder = Embedder()
embeddings = embedder.encode_documents(documents)

# Build FAISS index
faiss_index = build_faiss_index(embeddings)

# Fuzzy clustering
cluster_model = ClusterModel(num_clusters=20)
membership_matrix = cluster_model.fit(embeddings)

# Semantic cache
cache = SemanticCache(similarity_threshold=0.85)

# Stats
cache_hit_count = 0
cache_miss_count = 0

# ----------------------------
# Endpoints
# ----------------------------
@app.post("/query")
def query_endpoint(request: QueryRequest):
    global cache_hit_count, cache_miss_count
    query_text = request.query.strip()

    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        query_emb = embedder.encode_query(query_text)

        # Check semantic cache
        cached_result = cache.check_cache(query_emb)
        if cached_result:
            cache_hit_count += 1
            return {
                "query": query_text,
                "cache_hit": True,
                "matched_query": cached_result["query"],
                "similarity_score": cached_result["similarity_score"],
                "result": cached_result["result"],
                "dominant_cluster": cached_result["dominant_cluster"]
            }

        # Cache miss → FAISS search
        cache_miss_count += 1
        distances, indices = search_similar(faiss_index, query_emb, k=5)
        top_docs = [documents[i] for i in indices[0]]
        similarity_score = float(np.mean(1 - distances[0]))  # higher is better

        # Compute fuzzy cluster membership for the query
        cluster_membership = cluster_model.predict_query_membership(query_emb)
        dominant_cluster = cluster_model.get_dominant_cluster(cluster_membership)

        result = {
            "query": query_text,
            "cache_hit": False,
            "matched_query": query_text,
            "similarity_score": similarity_score,
            "result": top_docs,
            "dominant_cluster": dominant_cluster
        }

        # Add to cache
        cache.add_to_cache(query_emb, result)

        return result

    except Exception as e:
        # Catch unexpected errors and return 500
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/cache/stats")
def cache_stats():
    try:
        total_entries = cache.get_cache_size()
        hit_rate = cache_hit_count / (cache_hit_count + cache_miss_count) if (cache_hit_count + cache_miss_count) > 0 else 0
        return {
            "total_entries": total_entries,
            "hit_count": cache_hit_count,
            "miss_count": cache_miss_count,
            "hit_rate": round(hit_rate, 3)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve cache stats: {str(e)}")


@app.delete("/cache")
def flush_cache():
    global cache_hit_count, cache_miss_count
    try:
        cache.query_embeddings = []
        cache.cached_results = []
        cache_hit_count = 0
        cache_miss_count = 0
        return {"message": "Cache cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)