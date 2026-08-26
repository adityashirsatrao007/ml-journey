import numpy as np
from collections import Counter

class Node:
    """tree node — either a decision node or a leaf"""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature      # feature index to split on
        self.threshold = threshold  # threshold value
        self.left = left            # left child (<= threshold)
        self.right = right          # right child (> threshold)
        self.value = value          # class label (only for leaves)


class DecisionTree:
    """
    decision tree classifier using ID3-like algorithm.

    math:
        entropy:     H(S) = -Σ p_i * log2(p_i)
        info gain:   IG(S, A) = H(S) - Σ (|S_v|/|S|) * H(S_v)

        where S is the dataset, A is the feature, S_v is the subset where feature A = v
    """

    def __init__(self, max_depth=10, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def entropy(self, y):
        # H(S) = -Σ p_i * log2(p_i)
        counts = Counter(y)
        probs = [count / len(y) for count in counts.values()]
        # avoid log(0)
        return -sum(p * np.log2(p) for p in probs if p > 0)

    def information_gain(self, X, y, feature_idx, threshold):
        # split data
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask

        if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
            return 0

        # IG = H(parent) - weighted avg H(children)
        parent_entropy = self.entropy(y)

        n = len(y)
        n_left = np.sum(left_mask)
        n_right = np.sum(right_mask)

        child_entropy = (n_left / n) * self.entropy(y[left_mask]) + \
                        (n_right / n) * self.entropy(y[right_mask])

        return parent_entropy - child_entropy

    def best_split(self, X, y):
        best_gain = -1
        best_feature = None
        best_threshold = None

        n_features = X.shape[1]

        for feature_idx in range(n_features):
            # try unique values as thresholds
            thresholds = np.unique(X[:, feature_idx])

            for threshold in thresholds:
                gain = self.information_gain(X, y, feature_idx, threshold)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def build_tree(self, X, y, depth=0):
        n_samples = len(y)
        n_classes = len(np.unique(y))

        # stopping conditions
        if depth >= self.max_depth or n_classes == 1 or n_samples < self.min_samples_split:
            # leaf node — majority vote
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)

        # find best split
        feature, threshold, gain = self.best_split(X, y)

        if gain <= 0:
            # no good split found
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)

        # split data
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        # recursive build
        left_child = self.build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self.build_tree(X[right_mask], y[right_mask], depth + 1)

        return Node(feature=feature, threshold=threshold, left=left_child, right=right_child)

    def fit(self, X, y):
        self.root = self.build_tree(X, y)
        print(f"tree built with max_depth={self.max_depth}")

    def predict_one(self, x, node):
        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self.predict_one(x, node.left)
        else:
            return self.predict_one(x, node.right)

    def predict(self, X):
        return np.array([self.predict_one(x, self.root) for x in X])

    def score(self, X, y):
        preds = self.predict(X)
        return np.mean(preds == y)


if __name__ == "__main__":
    np.random.seed(42)

    # XOR-like dataset (hard for linear models)
    X = np.random.randn(200, 2)
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)  # XOR pattern

    # shuffle
    idx = np.random.permutation(200)
    X, y = X[idx], y[idx]

    # split
    split = 160
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # different depths
    for depth in [3, 5, 10, None]:
        max_d = depth if depth else 100
        model = DecisionTree(max_depth=max_d)
        model.fit(X_train, y_train)

        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        print(f"depth={depth}: train_acc={train_acc:.4f}, test_acc={test_acc:.4f}")

    # TODO: add pruning (pre-pruning or post-pruning)
    # TODO: add feature importance tracking
    # TODO: handle continuous vs categorical better