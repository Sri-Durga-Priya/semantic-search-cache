# cluster_model.py

import numpy as np
import skfuzzy as fuzz

class ClusterModel:
    """
    Implements fuzzy clustering for embeddings using Fuzzy C-Means.
    Each document can belong to multiple clusters with varying degrees.
    """

    def __init__(self, num_clusters=10, fuzziness=2):
        self.num_clusters = num_clusters       # Number of clusters to find
        self.fuzziness = fuzziness             # Fuzziness coefficient (>1) for soft membership
        self.cluster_centers = None            # Cluster centroids after training
        self.membership_matrix = None          # Soft membership of each document

    def fit(self, embeddings):
        """
        Train the fuzzy clustering model on document embeddings.

        Args:
            embeddings (np.array): Document embeddings (num_docs x embedding_dim)

        Returns:
            membership_matrix (np.array): Soft membership matrix (num_docs x num_clusters)
        """
        print("Training fuzzy clustering model...")
        data = embeddings.T  # skfuzzy expects features x samples

        # Perform Fuzzy C-Means clustering
        centers, membership, _, _, _, _, _ = fuzz.cluster.cmeans(
            data,
            c=self.num_clusters,
            m=self.fuzziness,
            error=0.005,
            maxiter=1000
        )

        self.cluster_centers = centers
        self.membership_matrix = membership.T  # Transpose to num_docs x num_clusters
        print("Clustering completed.")

        # Returning membership matrix for analysis or caching
        return self.membership_matrix

    def predict_query_membership(self, query_embedding):
        """
        Compute soft cluster membership for a single query embedding.

        Returns:
            membership_vector (np.array): Degree of membership to each cluster
        """
        query_embedding = np.array(query_embedding).reshape(-1, 1)
        membership, _, _, _, _, _ = fuzz.cluster.cmeans_predict(
            query_embedding,
            self.cluster_centers,
            self.fuzziness,
            error=0.005,
            maxiter=1000
        )
        return membership.flatten()

    def get_dominant_cluster(self, membership_vector):
        """
        Return the cluster index with highest membership for a document or query.
        """
        return int(np.argmax(membership_vector))