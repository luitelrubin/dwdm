import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_ = None

    def _euclidean_distance(self, a, b):
        return np.sqrt(np.sum((a - b) ** 2))

    def _initialize_centroids(self, X):
        if self.random_state:
            np.random.seed(self.random_state)
        indices = np.random.choice(X.shape[0], self.n_clusters, replace=False)
        return X[indices].copy()

    def _initialize_kmeans_plusplus(self, X):
        if self.random_state:
            np.random.seed(self.random_state)
        n_samples = X.shape[0]
        centroids = [X[np.random.randint(n_samples)]]
        for _ in range(1, self.n_clusters):
            distances = np.array(
                [min(self._euclidean_distance(x, c) for c in centroids) for x in X]
            )
            probs = distances / distances.sum()
            centroids.append(X[np.random.choice(n_samples, p=probs)])
        return np.array(centroids)

    def fit(self, X, init="random"):
        if isinstance(X, list):
            X = np.array(X)
        n_samples = X.shape[0]
        self.centroids = (
            self._initialize_kmeans_plusplus(X)
            if init == "kmeans++"
            else self._initialize_centroids(X)
        )
        self.labels = np.zeros(n_samples)

        for _ in range(self.max_iter):
            for i in range(n_samples):
                distances = [self._euclidean_distance(X[i], c) for c in self.centroids]
                self.labels[i] = np.argmin(distances)

            prev_centroids = self.centroids.copy()
            for k in range(self.n_clusters):
                cluster_points = X[self.labels == k]
                if len(cluster_points) > 0:
                    self.centroids[k] = np.mean(cluster_points, axis=0)

            shift = sum(
                self._euclidean_distance(self.centroids[k], prev_centroids[k])
                for k in range(self.n_clusters)
            )
            if shift < self.tol:
                break

        self.inertia_ = sum(
            self._euclidean_distance(X[i], self.centroids[int(self.labels[i])]) ** 2
            for i in range(n_samples)
        )
        return self

    def predict(self, X):
        if isinstance(X, list):
            X = np.array(X)
        labels = np.zeros(X.shape[0])
        for i in range(X.shape[0]):
            distances = [self._euclidean_distance(X[i], c) for c in self.centroids]
            labels[i] = np.argmin(distances)
        return labels

    def fit_predict(self, X, init="random"):
        self.fit(X, init)
        return self.labels

    def silhouette_score(self, X):
        if isinstance(X, list):
            X = np.array(X)
        n_samples = X.shape[0]
        if n_samples <= 1:
            return 0

        silhouette_vals = []
        for i in range(n_samples):
            cluster_i = self.labels[i]
            same_cluster = X[self.labels == cluster_i]
            other_clusters = set(self.labels) - {cluster_i}

            if len(same_cluster) <= 1 or not other_clusters:
                silhouette_vals.append(0)
                continue

            a_i = np.mean(
                [
                    self._euclidean_distance(X[i], p)
                    for p in same_cluster
                    if not np.array_equal(p, X[i])
                ]
            )
            b_i = min(
                np.mean(
                    [self._euclidean_distance(X[i], p) for p in X[self.labels == other]]
                )
                for other in other_clusters
            )
            s_i = (b_i - a_i) / max(a_i, b_i)
            silhouette_vals.append(s_i)

        return np.mean(silhouette_vals)


def elbow_method(X, max_k=10):
    inertias = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
    return inertias


if __name__ == "__main__":
    print("=" * 60)
    print("K-MEANS CLUSTERING")
    print("=" * 60)

    np.random.seed(42)
    cluster1 = np.random.randn(20, 2) + np.array([0, 0])
    cluster2 = np.random.randn(20, 2) + np.array([5, 5])
    cluster3 = np.random.randn(20, 2) + np.array([0, 5])
    X = np.vstack([cluster1, cluster2, cluster3])

    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X)

    print("Centroids:")
    for idx, centroid in enumerate(kmeans.centroids):
        print(f" Cluster {idx}: {centroid}")
    print(f"Inertia (SSE): {kmeans.inertia_:.4f}")
    print(f"Silhouette Score: {kmeans.silhouette_score(X):.4f}")

    print("\nSample assignments (first 5 per cluster):")
    for k in range(kmeans.n_clusters):
        cluster_indices = np.where(labels == k)[0][:5]
        print(f" Cluster {k}: indices {cluster_indices.tolist()}")

    print("\n" + "=" * 60)
    print("ELBOW METHOD (Inertia per K)")
    print("=" * 60)
    for k, inertia in enumerate(elbow_method(X, max_k=8), 1):
        print(f" K={k}: Inertia = {inertia:.4f}")
