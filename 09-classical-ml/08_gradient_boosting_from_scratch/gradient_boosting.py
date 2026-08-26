import numpy as np
from collections import Counter

class SimpleRegressionTree:
    """very simple regression tree for gradient boosting"""
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.tree = None

    def _build(self, X, y, depth=0):
        n = len(y)

        # leaf: predict mean
        if depth >= self.max_depth or n < 2 or len(np.unique(y)) == 1:
            return {'leaf': True, 'value': np.mean(y)}

        # find best split (exhaustive search)
        best_loss = float('inf')
        best_feature = None
        best_threshold = None

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                # MSE loss for this split
                left_mean = np.mean(y[left_mask])
                right_mean = np.mean(y[right_mask])
                loss = np.sum((y[left_mask] - left_mean)**2) + np.sum((y[right_mask] - right_mean)**2)

                if loss < best_loss:
                    best_loss = loss
                    best_feature = feature
                    best_threshold = threshold

        if best_feature is None:
            return {'leaf': True, 'value': np.mean(y)}

        left_mask = X[:, best_feature] <= best_threshold
        return {
            'leaf': False,
            'feature': best_feature,
            'threshold': best_threshold,
            'left': self._build(X[left_mask], y[left_mask], depth + 1),
            'right': self._build(X[~left_mask], y[~left_mask], depth + 1)
        }

    def fit(self, X, y):
        self.tree = self._build(X, y)

    def _predict_one(self, x, node):
        if node['leaf']:
            return node['value']
        if x[node['feature']] <= node['threshold']:
            return self._predict_one(x, node['left'])
        return self._predict_one(x, node['right'])

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])


class GradientBoosting:
    """
    gradient boosting for regression.

    math:
        F_0(x) = mean(y)  # initial prediction

        for m = 1 to M:
            1. compute pseudo-residuals: r_im = -∂L/∂F(x_i)
               for MSE loss: r_im = y_i - F_{m-1}(x_i)
            2. fit tree h_m to residuals r_m
            3. update: F_m(x) = F_{m-1}(x) + η * h_m(x)

        final: F_M(x) = F_0(x) + η * Σ h_m(x)

        where η is the learning rate (shrinkage)
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.initial_prediction = None
        self.losses = []

    def fit(self, X, y):
        # initial prediction: mean of y
        self.initial_prediction = np.mean(y)
        F = np.full(len(y), self.initial_prediction)

        self.trees = []

        for i in range(self.n_estimators):
            # pseudo-residuals (gradient of MSE loss w.r.t. prediction)
            # for MSE: L = (1/2)(y - F)², so -dL/dF = y - F
            residuals = y - F

            # fit tree to residuals
            tree = SimpleRegressionTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            self.trees.append(tree)

            # update prediction
            update = tree.predict(X)
            F = F + self.learning_rate * update

            # track loss
            loss = np.mean((y - F) ** 2)
            self.losses.append(loss)

            if (i + 1) % 20 == 0:
                print(f"estimator {i+1}/{self.n_estimators}: mse = {loss:.6f}")

    def predict(self, X):
        F = np.full(X.shape[0], self.initial_prediction)
        for tree in self.trees:
            F += self.learning_rate * tree.predict(X)
        return F

    def score(self, X, y):
        preds = self.predict(X)
        ss_res = np.sum((y - preds) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)


if __name__ == "__main__":
    np.random.seed(42)

    # regression problem
    X = np.random.randn(200, 3)
    # true function: y = sin(x1) + x2² - x3 + noise
    y = np.sin(X[:, 0]) + X[:, 1]**2 - X[:, 2] + np.random.randn(200) * 0.3

    # split
    idx = np.random.permutation(200)
    X, y = X[idx], y[idx]
    split = 160
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # train with different n_estimators
    for n_est in [10, 50, 100]:
        model = GradientBoosting(n_estimators=n_est, learning_rate=0.1, max_depth=3)
        model.fit(X_train, y_train)

        train_r2 = model.score(X_train, y_train)
        test_r2 = model.score(X_test, y_test)
        print(f"\nn_estimators={n_est}:")
        print(f"  train R² = {train_r2:.4f}")
        print(f"  test R² = {test_r2:.4f}")

    # TODO: implement gradient boosting for classification (log loss)
    # TODO: add subsampling (stochastic gradient boosting)
    # TODO: add early stopping based on validation loss
    # TODO: feature importance