import numpy as np


class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None
        self.core_sample_indices_ = None
        self.components_ = None

    def _euclidean_distance(self, a, b):
        return np.sqrt(np.sum((a - b) ** 2))

    def _neighborhood(self, X, point_idx):
        neighbors = []
        for i in range(X.shape[0]):
            if i == point_idx:
                continue
            if self._euclidean_distance(X[point_idx], X[i]) <= self.eps:
                neighbors.append(i)
        return neighbors

    def fit(self, X):
        if isinstance(X, list):
            X = np.array(X)
        n_samples = X.shape[0]
        labels = np.full(n_samples, -1)
        visited = np.zeros(n_samples, dtype=bool)
        cluster_id = 0

        for point_idx in range(n_samples):
            if visited[point_idx]:
                continue
            visited[point_idx] = True
            neighbors = self._neighborhood(X, point_idx)

            if len(neighbors) >= self.min_samples:
                self._expand_cluster(
                    X, labels, visited, point_idx, neighbors, cluster_id
                )
                cluster_id += 1
            else:
                labels[point_idx] = -1

        self.labels_ = labels
        self.core_sample_indices_ = np.where(labels != -1)[0]
        self.components_ = X[self.core_sample_indices_]
        return self

    def _expand_cluster(self, X, labels, visited, point_idx, neighbors, cluster_id):
        labels[point_idx] = cluster_id
        seeds = list(neighbors)

        while seeds:
            current_idx = seeds.pop(0)
            if not visited[current_idx]:
                visited[current_idx] = True
                current_neighbors = self._neighborhood(X, current_idx)
                if len(current_neighbors) >= self.min_samples:
                    for neighbor in current_neighbors:
                        if (
                            neighbor not in seeds
                            and labels[neighbor] == -1
                            and not visited[neighbor]
                        ):
                            seeds.append(neighbor)
            if labels[current_idx] == -1:
                labels[current_idx] = cluster_id

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_

    def number_of_clusters(self):
        if self.labels_ is None:
            return 0
        return len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)

    def number_of_noise_points(self):
        if self.labels_ is None:
            return 0
        return np.sum(self.labels_ == -1)


if __name__ == "__main__":
    print("=" * 60)
    print("DBSCAN CLUSTERING")
    print("=" * 60)

    np.random.seed(42)
    cluster1 = np.random.randn(30, 2) + np.array([0, 0])
    cluster2 = np.random.randn(30, 2) + np.array([5, 5])
    noise = np.random.uniform(-1, 6, (10, 2))
    X = np.vstack([cluster1, cluster2, noise])

    dbscan = DBSCAN(eps=0.8, min_samples=4)
    labels = dbscan.fit_predict(X)

    print(f"EPS: {dbscan.eps}, Min Samples: {dbscan.min_samples}")
    print(f"Number of clusters found: {dbscan.number_of_clusters()}")
    print(f"Noise points: {dbscan.number_of_noise_points()}")

    for k in range(dbscan.number_of_clusters()):
        cluster_points = X[labels == k]
        print(f" Cluster {k}: {len(cluster_points)} points")

    print("\n" + "=" * 60)
    print("DBSCAN with different epsilon values")
    print("=" * 60)

    X_simple = np.array(
        [
            [1, 1],
            [1, 2],
            [2, 1],
            [2, 2],
            [8, 8],
            [8, 9],
            [9, 8],
            [9, 9],
            [1, 8],
            [2, 9],
            [5, 5],
        ]
    )

    for eps in [1.0, 2.0, 3.0]:
        db = DBSCAN(eps=eps, min_samples=2)
        lab = db.fit_predict(X_simple)
        print(
            f"\nEPS={eps}: {db.number_of_clusters()} clusters, "
            f"{db.number_of_noise_points()} noise points"
        )
        for k in range(db.number_of_clusters()):
            pts = X_simple[lab == k]
            print(f" Cluster {k}: {pts.tolist()}")
        noise_pts = X_simple[lab == -1]
        if len(noise_pts) > 0:
            print(f" Noise: {noise_pts.tolist()}")
