import numpy as np
from collections import Counter

# inline decision tree (simplified version from 05)
class SimpleTree:
    """minimal decision tree for random forest"""
    def __init__(self, max_depth=10, max_features=None):
        self.max_depth = max_depth
        self.max_features = max_features
        self.root = None
        self.feature_indices = None  # subset of features for this tree

    def entropy(self, y):
        counts = Counter(y)
        probs = [c / len(y) for c in counts.values()]
        return -sum(p * np.log2(p) for p in probs if p > 0)

    def best_split(self, X, y):
        best_gain = -1
        best_feature = None
        best_threshold = None

        # random feature subsampling — this is the key to random forest!
        if self.max_features:
            n_features = X.shape[1]
            self.feature_indices = np.random.choice(n_features, self.max_features, replace=False)
        else:
            self.feature_indices = np.arange(X.shape[1])

        for feature_idx in self.feature_indices:
            thresholds = np.unique(X[:, feature_idx])
            for threshold in thresholds:
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                parent_entropy = self.entropy(y)
                n = len(y)
                child_entropy = (np.sum(left_mask) / n) * self.entropy(y[left_mask]) + \
                                (np.sum(right_mask) / n) * self.entropy(y[right_mask])
                gain = parent_entropy - child_entropy

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold

    def build(self, X, y, depth=0):
        if depth >= self.max_depth or len(np.unique(y)) == 1 or len(y) < 2:
            return {'leaf': True, 'value': Counter(y).most_common(1)[0][0]}

        feature, threshold = self.best_split(X, y)
        if feature is None:
            return {'leaf': True, 'value': Counter(y).most_common(1)[0][0]}

        left_mask = X[:, feature] <= threshold
        return {
            'leaf': False,
            'feature': feature,
            'threshold': threshold,
            'left': self.build(X[left_mask], y[left_mask], depth + 1),
            'right': self.build(X[~left_mask], y[~left_mask], depth + 1)
        }

    def fit(self, X, y):
        self.root = self.build(X, y)

    def predict_one(self, x, node):
        if node['leaf']:
            return node['value']
        if x[node['feature']] <= node['threshold']:
            return self.predict_one(x, node['left'])
        return self.predict_one(x, node['right'])

    def predict(self, X):
        return np.array([self.predict_one(x, self.root) for x in X])


class RandomForest:
    """
    random forest = bagging + random feature subsampling.

    1. bootstrap sample (sample with replacement)
    2. train decision tree on bootstrap sample
    3. at each split, only consider random subset of features
    4. aggregate predictions by majority vote
    """

    def __init__(self, n_trees=10, max_depth=10, max_features=None, bootstrap=True):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        n_samples = X.shape[0]

        for i in range(self.n_trees):
            # bootstrap sample
            if self.bootstrap:
                indices = np.random.choice(n_samples, n_samples, replace=True)
            else:
                indices = np.arange(n_samples)

            X_boot = X[indices]
            y_boot = y[indices]

            # number of features to consider at each split
            # default: sqrt(n_features) — common heuristic
            max_feat = self.max_features or int(np.sqrt(X.shape[1]))

            tree = SimpleTree(max_depth=self.max_depth, max_features=max_feat)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

            if (i + 1) % 5 == 0:
                print(f"built tree {i+1}/{self.n_trees}")

    def predict(self, X):
        # get predictions from all trees
        all_preds = np.array([tree.predict(X) for tree in self.trees])

        # majority vote
        predictions = []
        for i in range(X.shape[0]):
            votes = all_preds[:, i]
            most_common = Counter(votes).most_common(1)[0][0]
            predictions.append(most_common)

        return np.array(predictions)

    def score(self, X, y):
        preds = self.predict(X)
        return np.mean(preds == y)


if __name__ == "__main__":
    np.random.seed(42)

    # create noisy data
    X = np.random.randn(300, 5)
    # true relationship involves only first 3 features
    y = ((X[:, 0] + X[:, 1] * X[:, 2]) > 0).astype(int)

    # add some noise to last 2 features
    X[:, 3] += np.random.randn(300) * 2
    X[:, 4] += np.random.randn(300) * 2

    # shuffle and split
    idx = np.random.permutation(300)
    X, y = X[idx], y[idx]
    split = 240
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # compare single tree vs forest
    print("=== single tree ===")
    single = SimpleTree(max_depth=10, max_features=5)
    single.fit(X_train, y_train)
    print(f"train: {single.predict(X_train).mean() == y_train.mean():.4f}")
    single_train = np.mean(single.predict(X_train) == y_train)
    single_test = np.mean(single.predict(X_test) == y_test)
    print(f"train acc: {single_train:.4f}, test acc: {single_test:.4f}")

    print("\n=== random forest ===")
    forest = RandomForest(n_trees=20, max_depth=10)
    forest.fit(X_train, y_train)

    train_acc = forest.score(X_train, y_train)
    test_acc = forest.score(X_test, y_test)
    print(f"train acc: {train_acc:.4f}, test acc: {test_acc:.4f}")

    # TODO: implement oob (out-of-bag) scoring
    # TODO: feature importance via mean decrease in impurity
    # TODO: parallel training (trees are independent!)