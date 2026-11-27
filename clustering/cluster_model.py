# clustering/cluster_model.py  (replacement)
"""
Fuzzy C-Means on PCA-reduced embeddings.

Why: in 384 dimensions, Fuzzy C-Means with fuzziness m=2 pushes memberships
toward uniform (distances all look alike), which gave silhouette ~ 0.
Reducing dimension first and using a smaller m gives sharper, more meaningful
memberships. Tune with tune_clustering.py instead of guessing.
"""
import numpy as np
import skfuzzy as fuzz
from sklearn.decomposition import PCA


class ClusterModel:
    def __init__(self, num_clusters=15, fuzziness=1.4, n_components=32, seed=42):
        self.num_clusters = num_clusters
        self.fuzziness = fuzziness
        self.n_components = n_components
        self.seed = seed
        self.pca = None
        self.cluster_centers = None
        self.membership_matrix = None

    def fit(self, embeddings):
        print("Training fuzzy clustering model...")
        self.pca = PCA(n_components=self.n_components, random_state=self.seed)
        z = self.pca.fit_transform(embeddings)
        centers, u, *_ = fuzz.cluster.cmeans(
            z.T, c=self.num_clusters, m=self.fuzziness,
            error=0.005, maxiter=300, seed=self.seed,
        )
        self.cluster_centers = centers
        self.membership_matrix = u.T
        print("Clustering completed.")
        return self.membership_matrix

    def predict_query_membership(self, query_embedding):
        """Closed-form FCM membership: u_i = 1 / sum_j (d_i / d_j)^(2/(m-1)).
        No iterations, so it costs microseconds."""
        z = self.pca.transform(np.asarray(query_embedding).reshape(1, -1))[0]
        d = np.linalg.norm(self.cluster_centers - z, axis=1) + 1e-12
        inv = d ** (-2.0 / (self.fuzziness - 1.0))
        return inv / inv.sum()

    def get_dominant_cluster(self, membership_vector):
        return int(np.argmax(membership_vector))