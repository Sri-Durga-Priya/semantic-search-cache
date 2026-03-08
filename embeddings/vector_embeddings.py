# vector_embeddings.py

import faiss
import numpy as np

def build_faiss_index(embeddings):
    """
    Build a FAISS index for efficient similarity search.

    Args:
        embeddings (np.array or list): Document embeddings

    Returns:
        FAISS index ready for nearest neighbor search
    """
    # Ensure embeddings are float32 (required by FAISS)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]  # Vector dimensionality

    # Use inner product (cosine similarity works best with normalized embeddings)
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to the index
    index.add(embeddings)

    return index

def search_similar(index, query_vector, k=5):
    """
    Search for top-k similar documents given a query vector.

    Args:
        index: FAISS index
        query_vector: vector embedding of the query
        k: number of top results to return

    Returns:
        distances: similarity scores
        indices: indices of the top-k nearest documents
    """
    # Ensure query is a 2D float32 array
    query_vector = np.array(query_vector).astype("float32").reshape(1, -1)

    distances, indices = index.search(query_vector, k)

    return distances, indices