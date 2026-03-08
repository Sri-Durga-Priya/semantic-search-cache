# cluster_analysis.py

import numpy as np
from sklearn.metrics import silhouette_score

class ClusterAnalysis:
    """
    Provides analysis tools for fuzzy clustering results:
    - Silhouette score for cluster quality
    - Cluster distribution
    - Detect boundary (ambiguous) documents
    """

    def __init__(self, embeddings, membership):
        self.embeddings = embeddings            # Document embeddings
        self.membership = membership            # Soft membership matrix
        self.labels = np.argmax(membership, axis=1)  # Dominant cluster for each doc

    def silhouette(self):
        """
        Compute silhouette score for dominant cluster assignments.
        Higher score indicates well-separated clusters.
        """
        score = silhouette_score(self.embeddings, self.labels)
        return score

    def cluster_distribution(self):
        """
        Print the number of documents in each cluster.
        """
        unique, counts = np.unique(self.labels, return_counts=True)
        print("\nCluster Distribution:")
        for u, c in zip(unique, counts):
            print(f"Cluster {u}: {c} documents")

    def boundary_documents(self, threshold=0.1):
        """
        Identify boundary documents where top two cluster memberships
        are very close, indicating ambiguity.

        Args:
            threshold (float): Minimum difference between top two memberships
        """
        boundary_docs = []

        for i, row in enumerate(self.membership):
            sorted_probs = np.sort(row)
            # If top two memberships are close, document is on cluster boundary
            if sorted_probs[-1] - sorted_probs[-2] < threshold:
                boundary_docs.append(i)

        print("\nBoundary Documents (first 20 shown):")
        print(boundary_docs[:20])