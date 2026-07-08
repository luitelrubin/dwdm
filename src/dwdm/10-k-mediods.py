import numpy as np


class KMedoids:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.medoids = None
        self.labels = None
        self.cost_ = None

    def _euclidean_distance(self, a, b):
        return np.sqrt(np.sum((a - b) ** 2))

    def _manhattan_distance(self, a, b):
        return np.sum(np.abs(a - b))

    def _compute_distance_matrix(self, X, metric="euclidean"):
        n = X.shape[0]
        D = np.zeros((n, n))
        dist_fn = (
            self._euclidean_distance
            if metric == "euclidean"
            else self._manhattan_distance
        )
        for i in range(n):
            for j in range(i + 1, n):
                d = dist_fn(X[i], X[j])
                D[i, j] = d
                D[j, i] = d
        return D

    def fit(self, X, metric="euclidean"):
        if isinstance(X, list):
            X = np.array(X)
        n_samples = X.shape[0]
        if self.random_state:
            np.random.seed(self.random_state)

        D = self._compute_distance_matrix(X, metric)
        medoid_indices = list(
            np.random.choice(n_samples, self.n_clusters, replace=False)
        )
        self.medoids = X[medoid_indices].copy()
        self.labels = np.zeros(n_samples, dtype=int)
        prev_cost = float("inf")

        for iteration in range(self.max_iter):
            for i in range(n_samples):
                distances = [D[i, m_idx] for m_idx in medoid_indices]
                self.labels[i] = np.argmin(distances)

            current_cost = sum(
                D[i, medoid_indices[self.labels[i]]] for i in range(n_samples)
            )
            if abs(prev_cost - current_cost) < self.tol:
                break
            prev_cost = current_cost

            improved = True
            while improved:
                improved = False
                for k in range(self.n_clusters):
                    cluster_points_idx = np.where(self.labels == k)[0]
                    best_medoid_idx = medoid_indices[k]
                    best_cost = current_cost

                    for candidate_idx in cluster_points_idx:
                        if candidate_idx == medoid_indices[k]:
                            continue
                        new_medoid_indices = medoid_indices.copy()
                        new_medoid_indices[k] = candidate_idx
                        new_cost = sum(
                            min(D[i, m_idx] for m_idx in new_medoid_indices)
                            for i in range(n_samples)
                        )
                        if new_cost < best_cost - self.tol:
                            best_cost = new_cost
                            best_medoid_idx = candidate_idx
                            improved = True

                    if improved:
                        medoid_indices[k] = best_medoid_idx
                        current_cost = best_cost

            self.medoids = X[medoid_indices].copy()
            for i in range(n_samples):
                distances = [D[i, m_idx] for m_idx in medoid_indices]
                self.labels[i] = np.argmin(distances)
            break

        self.cost_ = current_cost
        return self

    def predict(self, X, metric="euclidean"):
        if isinstance(X, list):
            X = np.array(X)
        labels = np.zeros(X.shape[0], dtype=int)
        dist_fn = (
            self._euclidean_distance
            if metric == "euclidean"
            else self._manhattan_distance
        )
        for i in range(X.shape[0]):
            distances = [dist_fn(X[i], medoid) for medoid in self.medoids]
            labels[i] = np.argmin(distances)
        return labels

    def fit_predict(self, X, metric="euclidean"):
        self.fit(X, metric)
        return self.labels


if __name__ == "__main__":
    print("=" * 60)
    print("K-MEDOIDS CLUSTERING")
    print("=" * 60)

    np.random.seed(42)
    cluster1 = np.random.randn(15, 2) + np.array([0, 0])
    cluster2 = np.random.randn(15, 2) + np.array([5, 5])
    cluster3 = np.random.randn(15, 2) + np.array([0, 5])
    X = np.vstack([cluster1, cluster2, cluster3])

    kmedoids = KMedoids(n_clusters=3, random_state=42)
    labels = kmedoids.fit_predict(X, metric="euclidean")

    print("Medoids (actual data points):")
    for idx, medoid in enumerate(kmedoids.medoids):
        print(f" Cluster {idx}: {medoid}")
    print(f"Total Cost: {kmedoids.cost_:.4f}")

    print("\nSample assignments (first 5 per cluster):")
    for k in range(kmedoids.n_clusters):
        cluster_indices = np.where(labels == k)[0][:5]
        print(f" Cluster {k}: indices {cluster_indices.tolist()}")

    print("\n" + "=" * 60)
    print("K-MEDOIDS with Manhattan distance")
    print("=" * 60)

    X_simple = np.array(
        [[1, 1], [1, 2], [2, 1], [2, 2], [7, 7], [7, 8], [8, 7], [8, 8], [1, 7], [2, 8]]
    )

    km2 = KMedoids(n_clusters=3, random_state=42)
    labels2 = km2.fit_predict(X_simple, metric="manhattan")

    print("Clusters (Manhattan distance):")
    for k in range(km2.n_clusters):
        points = X_simple[labels2 == k]
        print(f" Cluster {k}: {points.tolist()}, Medoid: {km2.medoids[k]}")
