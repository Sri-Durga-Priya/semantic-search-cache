import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SemanticCache:
    """
    Semantic Cache integrated with FAISS embeddings.

    Concept:
    --------
    1. FAISS handles fast vector search for documents.
       - Each document and query is represented as a dense vector.
       - FAISS quickly finds nearest neighbors instead of scanning all docs.

    2. Semantic Cache avoids recomputation for very similar queries:
       - If a new query is similar to a previously seen query, we return the cached result.
       - Otherwise, FAISS is called to search the dataset.

    Together:
    ---------
    Cache → avoids repeated work for similar queries
    FAISS → retrieves nearest documents quickly
    """

    def __init__(self, similarity_threshold=0.90):
        self.similarity_threshold = similarity_threshold
        self.query_embeddings = []
        self.cached_results = []
        print("\n[Semantic Cache] Initialized. Will store past query results to save computation.")

    def check_cache(self, query_embedding):
        """
        Check if a similar query exists in cache.
        Returns cached result if similarity >= threshold, else None.
        """
        if len(self.query_embeddings) == 0:
            print("\n[Cache] Empty → FAISS will perform nearest neighbor search.")
            return None

        similarities = cosine_similarity([query_embedding], self.query_embeddings)[0]
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]

        print(f"\n[Cache] Highest similarity with past query: {best_score:.3f}")

        if best_score >= self.similarity_threshold:
            print("[Cache] Cache hit! Returning stored result.")
            return self.cached_results[best_idx]

        print("[Cache] No similar query found → Proceeding with FAISS search.")
        return None

    def add_to_cache(self, query_embedding, result):
        """
        Add a query and its search result to cache.
        """
        self.query_embeddings.append(query_embedding)
        self.cached_results.append(result)
        print(f"[Cache] Query stored in cache. Total cached queries: {len(self.query_embeddings)}")

    def get_cache_size(self):
        return len(self.query_embeddings)