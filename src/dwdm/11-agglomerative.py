import numpy as np


class AgglomerativeClustering:
    def __init__(self, n_clusters=2, linkage="single"):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = None
        self.merge_history = []

    def _euclidean_distance(self, a, b):
        return np.sqrt(np.sum((a - b) ** 2))

    def _cluster_distance(self, cluster_a, cluster_b):
        min_dist = float("inf")
        max_dist = -float("inf")
        sum_dist = 0
        count = 0

        for i in cluster_a:
            for j in cluster_b:
                d = self._euclidean_distance(i, j)
                if d < min_dist:
                    min_dist = d
                if d > max_dist:
                    max_dist = d
                sum_dist += d
                count += 1

        if self.linkage == "single":
            return min_dist
        elif self.linkage == "complete":
            return max_dist
        elif self.linkage == "average":
            return sum_dist / count
        else:
            return min_dist

    def fit(self, X):
        if isinstance(X, list):
            X = np.array(X)
        n_samples = X.shape[0]
        clusters = [[i] for i in range(n_samples)]
        iteration = 0

        while len(clusters) > self.n_clusters:
            n_clusters_current = len(clusters)
            min_dist = float("inf")
            merge_pair = (0, 1)

            for i in range(n_clusters_current):
                for j in range(i + 1, n_clusters_current):
                    dist = self._cluster_distance(
                        [X[idx] for idx in clusters[i]], [X[idx] for idx in clusters[j]]
                    )
                    if dist < min_dist:
                        min_dist = dist
                        merge_pair = (i, j)

            i, j = merge_pair
            merged_cluster = clusters[i] + clusters[j]
            if j < i:
                i, j = j, i
            clusters.pop(j)
            clusters.pop(i)
            clusters.append(merged_cluster)

            self.merge_history.append(
                {
                    "iteration": iteration,
                    "merged": (i, j),
                    "distance": min_dist,
                    "size": len(merged_cluster),
                }
            )
            iteration += 1

        self.labels_ = np.zeros(n_samples, dtype=int)
        for cluster_idx, cluster in enumerate(clusters):
            for sample_idx in cluster:
                self.labels_[sample_idx] = cluster_idx
        return self

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_

    def dendrogram_data(self):
        return self.merge_history


if __name__ == "__main__":
    print("=" * 60)
    print("AGGLOMERATIVE CLUSTERING (Hierarchical)")
    print("=" * 60)

    X = np.array(
        [[1, 1], [1, 2], [2, 1], [2, 2], [8, 8], [8, 9], [9, 8], [9, 9], [1, 8], [2, 9]]
    )

    for linkage in ["single", "complete", "average"]:
        print(f"\n--- Linkage: {linkage.upper()} ---")
        agg = AgglomerativeClustering(n_clusters=3, linkage=linkage)
        labels = agg.fit_predict(X)
        for k in range(3):
            points = X[labels == k]
            print(f" Cluster {k}: {points.tolist()}")

        print(" Merge history:")
        for merge in agg.merge_history:
            print(
                f" Iter {merge['iteration']}: "
                f"merged clusters at indices {merge['merged']}, "
                f"distance={merge['distance']:.4f}, "
                f"size={merge['size']}"
            )

    print("\n" + "=" * 60)
    print("AGGLOMERATIVE ON RANDOM DATA")
    print("=" * 60)

    np.random.seed(42)
    cluster1 = np.random.randn(10, 2) + np.array([0, 0])
    cluster2 = np.random.randn(10, 2) + np.array([5, 5])
    X_random = np.vstack([cluster1, cluster2])

    agg_random = AgglomerativeClustering(n_clusters=2, linkage="single")
    labels_random = agg_random.fit_predict(X_random)
    print(f"Cluster sizes: {np.sum(labels_random == 0)}, {np.sum(labels_random == 1)}")
