import numpy as np
from collections import Counter

class KNN:
    """
    k-nearest neighbors classifier.

    math:
        euclidean distance: d(x1, x2) = sqrt(Σ(x1_i - x2_i)²)
        prediction: majority vote of k nearest neighbors

    no training phase — just store the data. lazy learner.
    """

    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        # just store the data. that's literally it.
        self.X_train = X
        self.y_train = y

    def euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X):
        predictions = []
        for x in X:
            # compute distances to all training points
            distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]

            # get k nearest indices
            k_indices = np.argsort(distances)[:self.k]

            # get labels of k nearest
            k_nearest_labels = self.y_train[k_indices]

            # majority vote
            most_common = Counter(k_nearest_labels).most_common(1)
            predictions.append(most_common[0][0])

        return np.array(predictions)

    def score(self, X, y):
        preds = self.predict(X)
        return np.mean(preds == y)


if __name__ == "__main__":
    np.random.seed(42)

    # create some cluster data
    # class 0
    X0 = np.random.randn(30, 2) + np.array([1, 1])
    # class 1
    X1 = np.random.randn(30, 2) + np.array([5, 5])
    # class 2
    X2 = np.random.randn(30, 2) + np.array([1, 5])

    X = np.vstack([X0, X1, X2])
    y = np.array([0]*30 + [1]*30 + [2]*30)

    # shuffle
    idx = np.random.permutation(90)
    X, y = X[idx], y[idx]

    # split
    split = 70
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # try different k values
    for k in [1, 3, 5, 7]:
        model = KNN(k=k)
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        print(f"k={k}: accuracy = {acc:.4f}")

    # TODO: implement weighted voting (closer neighbors get more say)
    # TODO: implement manhattan distance option
    # TODO: this is O(n) per prediction, pretty slow for big datasets