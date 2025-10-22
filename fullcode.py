import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.utils import check_random_state

# ===================== BASIC K-MEANS =====================
class BasicKMeans:
    def __init__(self, n_clusters=4, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = np.random.RandomState(random_state)

    def _init_centroids(self, X):
        indices = self.random_state.choice(len(X), self.n_clusters, replace=False)
        return X[indices]

    def fit(self, X):
        X = np.asarray(X)
        centroids = self._init_centroids(X)

        for _ in range(self.max_iter):
            distances = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(distances, axis=1)
            new_centroids = np.array([
                X[labels == k].mean(axis=0) if np.any(labels == k)
                else centroids[k] for k in range(self.n_clusters)
            ])
            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            if shift < self.tol:
                break

        self.cluster_centers_ = centroids
        self.labels_ = np.argmin(
            np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2), axis=1
        )
        self.inertia_ = np.sum((X - centroids[self.labels_]) ** 2)
        return self


# ===================== IMPROVED ACCURATE K-MEANS =====================
class ImprovedKMeans:
    def __init__(self, n_clusters=4, n_init=10, max_iter=500, tol=1e-5,
                 alpha=0.05, random_state=None):
        """
        alpha: fraction of farthest points to ignore in centroid updates (trimmed K-Means)
        """
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.alpha = alpha
        self.random_state = check_random_state(random_state)

    def _kmeans_plus_plus_init(self, X, k):
        rng = self.random_state
        n_samples = len(X)
        centers = [X[rng.randint(0, n_samples)]]
        for _ in range(1, k):
            dist_sq = np.min(
                np.linalg.norm(X[:, None] - np.array(centers)[None, :], axis=2) ** 2,
                axis=1,
            )
            probs = dist_sq / np.sum(dist_sq)
            cumulative = np.cumsum(probs)
            r = rng.rand()
            next_center = X[np.searchsorted(cumulative, r)]
            centers.append(next_center)
        return np.array(centers)

    def _trimmed_update(self, X, labels, centers):
        """Recompute centers ignoring farthest alpha% points"""
        n = len(X)
        dists = np.linalg.norm(X - centers[labels], axis=1)
        keep = np.argsort(dists)[: int((1 - self.alpha) * n)]
        new_centers = np.zeros_like(centers)
        for k in range(self.n_clusters):
            members = X[keep][labels[keep] == k]
            if len(members) > 0:
                new_centers[k] = members.mean(axis=0)
            else:
                new_centers[k] = centers[k]
        return new_centers

    def _single_fit(self, X):
        best_inertia = np.inf
        best_centers = None
        best_labels = None

        for _ in range(self.n_init):
            centers = self._kmeans_plus_plus_init(X, self.n_clusters)
            for _ in range(self.max_iter):
                distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
                labels = np.argmin(distances, axis=1)
                new_centers = self._trimmed_update(X, labels, centers)
                shift = np.linalg.norm(new_centers - centers)
                centers = new_centers
                if shift < self.tol:
                    break
            inertia = np.sum((X - centers[labels]) ** 2)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels
        return best_centers, best_labels, best_inertia

    def fit(self, X):
        X = np.asarray(X)
        self.cluster_centers_, self.labels_, self.inertia_ = self._single_fit(X)
        return self


# ===================== DEMO + ACCURACY CALCULATION =====================
if __name__ == "__main__":
    rng = np.random.RandomState(42)

    # Create dataset (with 4 clusters)
    X, y_true = make_blobs(
        n_samples=700, centers=4,
        cluster_std=[0.7, 0.8, 0.9, 0.6], random_state=42
    )

    # Add outliers (not part of true labels)
    outliers = rng.uniform(low=-9, high=9, size=(50, X.shape[1]))
    X = np.vstack([X, outliers])  # 700 + 50 = 750 points

    # Train both models
    basic = BasicKMeans(n_clusters=4, random_state=42).fit(X)
    improved = ImprovedKMeans(n_clusters=4, n_init=15, alpha=0.07, random_state=42).fit(X)

    # Calculate accuracy only on the first 700 true-labeled samples
    true_labels = y_true
    pred_basic = basic.labels_[:len(true_labels)]
    pred_improved = improved.labels_[:len(true_labels)]

    # Compute accuracy in percentage
    acc_basic = adjusted_rand_score(true_labels, pred_basic) * 100
    acc_improved = adjusted_rand_score(true_labels, pred_improved) * 100

    # Compute Silhouette scores
    sil_basic = silhouette_score(X, basic.labels_)
    sil_improved = silhouette_score(X, improved.labels_)

    # Print results
    print("\n=== CLUSTERING ACCURACY COMPARISON ===")
    print(f"Basic K-Means Accuracy: {acc_basic:.2f}%")
    print(f"Improved K-Means Accuracy: {acc_improved:.2f}%")

    print("\n=== QUALITY METRICS ===")
    print(f"Basic -> Inertia: {basic.inertia_:.2f}, Silhouette: {sil_basic:.4f}")
    print(f"Improved -> Inertia: {improved.inertia_:.2f}, Silhouette: {sil_improved:.4f}")
