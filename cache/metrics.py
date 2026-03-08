# metrics.py

import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.metrics import silhouette_score, davies_bouldin_score
from clustering.cluster_model import ClusterModel
def evaluate_clusters(embeddings, membership_matrix, boundary_threshold=0.1):
    """
    Compute cluster metrics and visualize clusters & boundary documents.

    Args:
        embeddings (np.array): Document embeddings (num_docs x dim)
        membership_matrix (np.array): Soft membership (num_docs x num_clusters)
        boundary_threshold (float): Threshold to detect boundary docs

    Returns:
        dict: Metrics including silhouette, Davies-Bouldin, and boundary docs
    """

    dominant_clusters = np.argmax(membership_matrix, axis=1)

    # -------------------------
    # Compute metrics
    # -------------------------
    sil_score = silhouette_score(embeddings, dominant_clusters)
    db_score = davies_bouldin_score(embeddings, dominant_clusters)
    
    print("\n=== Cluster Metrics ===")
    print(f"Silhouette Score: {sil_score:.3f}")
    print(f"Davies-Bouldin Index: {db_score:.3f}")

    # -------------------------
    # Cluster distribution
    # -------------------------
    unique, counts = np.unique(dominant_clusters, return_counts=True)
    print("\nCluster Distribution:")
    for u, c in zip(unique, counts):
        print(f"Cluster {u}: {c} documents")

    # -------------------------
    # Detect boundary documents
    # -------------------------
    max_prob = membership_matrix.max(axis=1)
    boundary_docs = np.where(max_prob < (max_prob.mean() + boundary_threshold))[0]
    print(f"\nBoundary Documents (first 20 indices): {boundary_docs[:20]}")
    print(f"Total Boundary Documents: {len(boundary_docs)}")

    # -------------------------
    # Visualize clusters using UMAP
    # -------------------------
    reducer = umap.UMAP(random_state=42)
    embedding_2d = reducer.fit_transform(embeddings)

    plt.figure(figsize=(10,6))
    plt.scatter(embedding_2d[:,0], embedding_2d[:,1],
                c=dominant_clusters, cmap='tab20', alpha=0.7)
    plt.title("Clusters (UMAP projection)")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.show()

    # Highlight boundary documents
    if len(boundary_docs) > 0:
        plt.figure(figsize=(10,6))
        plt.scatter(embedding_2d[:,0], embedding_2d[:,1],
                    c=dominant_clusters, cmap='tab20', alpha=0.5)
        plt.scatter(embedding_2d[boundary_docs,0],
                    embedding_2d[boundary_docs,1],
                    color='red', marker='x', label='Boundary Docs')
        plt.title("Clusters with Boundary Documents Highlighted")
        plt.xlabel("UMAP 1")
        plt.ylabel("UMAP 2")
        plt.legend()
        plt.show()

    return {
        "silhouette": sil_score,
        "davies_bouldin": db_score,
        "boundary_docs": boundary_docs,
        "dominant_clusters": dominant_clusters
    }


def evaluate_cache(cache):
    """
    Plot cache performance metrics: hits/misses and similarity distribution.

    Args:
        cache: Cache object with .hit_history, .miss_history,
               .hit_similarities, .miss_similarities
    """

    print("\n=== Cache Metrics ===")
    print(f"Total Queries: {len(cache.hit_history)}")
    print(f"Total Hits: {sum(cache.hit_history)}")
    print(f"Total Misses: {sum(cache.miss_history)}")
    
    # Hits / Misses over time
    plt.figure(figsize=(8,5))
    plt.plot(cache.hit_history, label='Cache Hits')
    plt.plot(cache.miss_history, label='Cache Misses')
    plt.xlabel("Query Index")
    plt.ylabel("Count")
    plt.title("Cache Performance Over Time")
    plt.legend()
    plt.show()

    # Similarity scores distribution
    plt.figure(figsize=(8,5))
    plt.hist(cache.hit_similarities, bins=20, alpha=0.7, label='Hits')
    plt.hist(cache.miss_similarities, bins=20, alpha=0.7, label='Misses')
    plt.xlabel("Query Similarity")
    plt.ylabel("Frequency")
    plt.title("Query Similarity Distribution")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    import numpy as np
    from clustering.cluster_model import ClusterModel

    # ----------------------
    # Example embeddings
    # ----------------------
    np.random.seed(42)
    embeddings = np.random.rand(50, 16)  # 50 docs, 16-dim embeddings

    # ----------------------
    # Train fuzzy clustering
    # ----------------------
    cluster_model = ClusterModel(num_clusters=5, fuzziness=2)
    membership_matrix = cluster_model.fit(embeddings)

    # ----------------------
    # Evaluate clusters
    # ----------------------
    metrics = evaluate_clusters(embeddings, membership_matrix, boundary_threshold=0.1)

    # ----------------------
    # Example cache evaluation
    # ----------------------
    class MockCache:
        def __init__(self):
            self.hit_history = [1,2,3,4,5,6,7]
            self.miss_history = [2,1,3,1,4,2,3]
            self.hit_similarities = np.random.rand(7)
            self.miss_similarities = np.random.rand(7)

    cache = MockCache()
    evaluate_cache(cache)