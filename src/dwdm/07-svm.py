import numpy as np


class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        y_ = np.where(y <= 0, -1, 1)
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.w) - self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (
                        2 * self.lambda_param * self.w - np.dot(x_i, y_[idx])
                    )
                    self.b -= self.lr * y_[idx]

    def predict(self, X):
        return np.sign(np.dot(X, self.w) - self.b)


class KernelSVM:
    def __init__(
        self, kernel="linear", C=1.0, gamma=0.1, degree=3, tol=1e-3, max_iter=100
    ):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.tol = tol
        self.max_iter = max_iter
        self.alpha = None
        self.b = 0
        self.X = None
        self.y = None
        self.support_vectors = None

    def _kernel_func(self, x1, x2):
        if self.kernel == "linear":
            return np.dot(x1, x2)
        elif self.kernel == "rbf":
            diff = x1 - x2
            return np.exp(-self.gamma * np.dot(diff, diff))
        elif self.kernel == "poly":
            return (np.dot(x1, x2) + 1) ** self.degree

    def fit(self, X, y):
        n_samples = X.shape[0]
        self.X = X
        self.y = np.where(y <= 0, -1, 1)

        K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                K[i, j] = self._kernel_func(X[i], X[j])

        alpha = np.zeros(n_samples)
        b = 0

        for iteration in range(self.max_iter):
            alpha_prev = alpha.copy()
            for i in range(n_samples):
                pred_i = np.sum(alpha * self.y * K[i]) + b
                error_i = pred_i - self.y[i]

                if (self.y[i] * error_i < -self.tol and alpha[i] < self.C) or (
                    self.y[i] * error_i > self.tol and alpha[i] > 0
                ):
                    j = np.random.randint(0, n_samples)
                    while j == i:
                        j = np.random.randint(0, n_samples)

                    pred_j = np.sum(alpha * self.y * K[j]) + b
                    error_j = pred_j - self.y[j]

                    alpha_i_old, alpha_j_old = alpha[i], alpha[j]

                    if self.y[i] != self.y[j]:
                        L = max(0, alpha[j] - alpha[i])
                        H = min(self.C, self.C + alpha[j] - alpha[i])
                    else:
                        L = max(0, alpha[i] + alpha[j] - self.C)
                        H = min(self.C, alpha[i] + alpha[j])

                    if L == H:
                        continue

                    eta = 2 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= 0:
                        continue

                    alpha[j] -= self.y[j] * (error_i - error_j) / eta
                    alpha[j] = np.clip(alpha[j], L, H)

                    if abs(alpha[j] - alpha_j_old) < 1e-5:
                        continue

                    alpha[i] += self.y[i] * self.y[j] * (alpha_j_old - alpha[j])

                    b1 = (
                        b
                        - error_i
                        - self.y[i] * (alpha[i] - alpha_i_old) * K[i, i]
                        - self.y[j] * (alpha[j] - alpha_j_old) * K[i, j]
                    )
                    b2 = (
                        b
                        - error_j
                        - self.y[i] * (alpha[i] - alpha_i_old) * K[i, j]
                        - self.y[j] * (alpha[j] - alpha_j_old) * K[j, j]
                    )

                    if 0 < alpha[i] < self.C:
                        b = b1
                    elif 0 < alpha[j] < self.C:
                        b = b2
                    else:
                        b = (b1 + b2) / 2

            if np.linalg.norm(alpha - alpha_prev) < self.tol:
                break

        self.alpha = alpha
        self.b = b
        support_vector_mask = alpha > 1e-5
        self.support_vectors = X[np.where(support_vector_mask)[0]]

    def predict(self, X):
        y_pred = []
        for x in X:
            pred = sum(
                self.alpha[i] * self.y[i] * self._kernel_func(self.X[i], x)
                for i in range(len(self.alpha))
            )
            y_pred.append(np.sign(pred + self.b))
        return np.array(y_pred)


if __name__ == "__main__":
    print("=" * 60)
    print("SVM CLASSIFICATION (Linear - Gradient Descent)")
    print("=" * 60)

    X = np.array(
        [
            [2.0, 3.0],
            [1.0, 2.0],
            [2.0, 1.0],
            [3.0, 2.0],
            [5.0, 6.0],
            [6.0, 5.0],
            [5.0, 7.0],
            [7.0, 6.0],
            [8.0, 1.0],
        ]
    )
    y = np.array([-1, -1, -1, -1, 1, 1, 1, 1, -1])

    svm = SVM(learning_rate=0.001, lambda_param=0.01, n_iters=1000)
    svm.fit(X, y)
    predictions = svm.predict(X)
    accuracy = np.mean(predictions == np.where(y <= 0, -1, 1))

    print(f"Weights: {svm.w}, Bias: {svm.b}")
    print(f"Training Accuracy: {accuracy * 100:.2f}%")

    test_X = np.array([[2.5, 2.0], [6.0, 6.0]])
    test_pred = svm.predict(test_X)
    for pt, pred in zip(test_X, test_pred):
        print(f"Point {pt} -> Class {'+1' if pred > 0 else '-1'}")

    print("\n" + "=" * 60)
    print("SVM CLASSIFICATION (Kernel - SMO Style)")
    print("=" * 60)

    X_circle = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 2.0],
            [2.0, 3.0],
            [3.0, 3.0],
        ]
    )
    y_circle = np.array([-1, -1, -1, -1, 1, 1, 1, 1])

    ksvm = KernelSVM(kernel="rbf", C=1.0, gamma=0.5)
    ksvm.fit(X_circle, y_circle)
    kernel_preds = ksvm.predict(X_circle)
    kernel_acc = np.mean(kernel_preds == np.where(y_circle <= 0, -1, 1))

    print(f"Kernel SVM Accuracy: {kernel_acc * 100:.2f}%")
    print(f"Support vectors:\n{ksvm.support_vectors}")
