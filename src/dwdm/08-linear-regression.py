import numpy as np


class LinearRegression:
    def __init__(self, fit_intercept=True):
        self.coef_ = None
        self.intercept_ = 0
        self.fit_intercept = fit_intercept

    def fit_closed_form(self, X, y):
        if self.fit_intercept:
            X = np.c_[np.ones(X.shape[0]), X]
        XtX = X.T @ X
        XtX_inv = np.linalg.inv(XtX)
        theta = XtX_inv @ X.T @ y
        if self.fit_intercept:
            self.intercept_ = float(theta[0])
            self.coef_ = theta[1:]
        else:
            self.coef_ = theta

    def fit_gradient_descent(self, X, y, learning_rate=0.01, n_iters=1000):
        n_samples, n_features = X.shape
        if self.fit_intercept:
            X = np.c_[np.ones(n_samples), X]
            n_features += 1
        theta = np.zeros(n_features)
        for _ in range(n_iters):
            y_pred = X @ theta
            gradient = (2 / n_samples) * X.T @ (y_pred - y)
            theta -= learning_rate * gradient
        if self.fit_intercept:
            self.intercept_ = float(theta[0])
            self.coef_ = theta[1:]
        else:
            self.coef_ = theta

    def predict(self, X):
        return X @ self.coef_ + self.intercept_

    def r2_score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)

    def mse(self, X, y):
        y_pred = self.predict(X)
        return np.mean((y - y_pred) ** 2)


class PolynomialRegression:
    def __init__(self, degree=2):
        self.degree = degree
        self.lr = LinearRegression()

    def _polynomial_features(self, X):
        n_samples, n_features = X.shape
        poly_features = [X]
        for d in range(2, self.degree + 1):
            for feat_idx in range(n_features):
                poly_features.append(X[:, feat_idx : feat_idx + 1] ** d)
        return np.hstack(poly_features)

    def fit(self, X, y):
        X_poly = self._polynomial_features(X)
        self.lr.fit_closed_form(X_poly, y)
        self.coef_ = self.lr.coef_
        self.intercept_ = self.lr.intercept_

    def predict(self, X):
        X_poly = self._polynomial_features(X)
        return self.lr.predict(X_poly)


if __name__ == "__main__":
    print("=" * 60)
    print("LINEAR REGRESSION")
    print("=" * 60)

    np.random.seed(42)
    X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
    true_coef = 2.5
    true_intercept = 1.3
    noise = np.random.randn(10) * 0.5
    y = true_intercept + true_coef * X.flatten() + noise

    lr = LinearRegression()
    lr.fit_closed_form(X, y)
    y_pred = lr.predict(X)
    r2 = lr.r2_score(X, y)
    mse_val = lr.mse(X, y)

    print(f"True: y = {true_intercept} + {true_coef}x")
    print(f"Learned: y = {lr.intercept_:.4f} + {lr.coef_[0]:.4f}x")
    print(f"R² Score: {r2:.4f}")
    print(f"MSE: {mse_val:.4f}")

    print("\nX -> Predicted")
    for xi, yi in zip(X.flatten(), y_pred):
        print(f"{xi} -> {yi:.4f}")

    print("\n" + "=" * 60)
    print("LINEAR REGRESSION (Gradient Descent)")
    print("=" * 60)

    lr_gd = LinearRegression()
    lr_gd.fit_gradient_descent(X, y, learning_rate=0.01, n_iters=1000)
    print(f"GD - y = {lr_gd.intercept_:.4f} + {lr_gd.coef_[0]:.4f}x")
    print(f"GD - R²: {lr_gd.r2_score(X, y):.4f}")

    print("\n" + "=" * 60)
    print("POLYNOMIAL REGRESSION")
    print("=" * 60)

    X_poly = np.array([[1], [2], [3], [4], [5]])
    y_poly = np.array([1, 4, 9, 16, 25])

    pr = PolynomialRegression(degree=2)
    pr.fit(X_poly, y_poly)
    poly_pred = pr.predict(X_poly)

    print("X -> True -> Predicted")
    for xi, yt, yp in zip(X_poly.flatten(), y_poly, poly_pred):
        print(f"{xi} -> {yt} -> {yp:.2f}")
