import numpy as np

class SVM:
    """
    simplified SVM for binary classification using hinge loss + SGD.

    math:
        hinge loss:  L = (1/n) * Σ max(0, 1 - y_i * (w·x_i + b))
        L2 reg:      λ * ||w||²
        total loss:  L_total = L + λ * ||w||²

        gradient (when y_i * (w·x_i + b) < 1):
            dw = -y_i * x_i + 2λw
            db = -y_i
        gradient (when margin is satisfied):
            dw = 2λw
            db = 0

        note: y must be {-1, +1} for hinge loss
    """

    def __init__(self, lr=0.001, epochs=1000, lambda_param=0.01):
        self.lr = lr
        self.epochs = epochs
        self.lambda_param = lambda_param  # regularization strength
        self.w = None
        self.b = None
        self.losses = []

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # convert labels to {-1, +1} if they're {0, 1}
        self.classes = np.unique(y)
        if 0 in self.classes and 1 in self.classes:
            y = np.where(y == 0, -1, 1)

        # init weights
        self.w = np.zeros(n_features)
        self.b = 0

        for epoch in range(self.epochs):
            # shuffle data each epoch
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            epoch_loss = 0

            for idx in range(n_samples):
                x_i = X_shuffled[idx]
                y_i = y_shuffled[idx]

                # compute margin: y_i * (w·x_i + b)
                margin = y_i * (np.dot(self.w, x_i) + self.b)

                # hinge loss for this sample
                sample_loss = max(0, 1 - margin)
                epoch_loss += sample_loss

                # gradient
                if margin < 1:
                    # misclassified or within margin
                    dw = -y_i * x_i + 2 * self.lambda_param * self.w
                    db = -y_i
                else:
                    # correctly classified with good margin
                    dw = 2 * self.lambda_param * self.w
                    db = 0

                # update
                self.w -= self.lr * dw
                self.b -= self.lr * db

            avg_loss = epoch_loss / n_samples
            # add regularization term to loss
            reg_loss = avg_loss + self.lambda_param * np.sum(self.w ** 2)
            self.losses.append(reg_loss)

            if epoch % 200 == 0:
                # compute accuracy
                preds = self.predict(X)
                acc = np.mean(preds == y)
                print(f"epoch {epoch}: loss = {reg_loss:.6f}, acc = {acc:.4f}")

    def predict(self, X):
        linear = X @ self.w + self.b
        return np.where(linear >= 0, 1, -1)

    def score(self, X, y):
        # convert y to {-1, +1} if needed
        if 0 in np.unique(y) and 1 in np.unique(y):
            y = np.where(y == 0, -1, 1)
        preds = self.predict(X)
        return np.mean(preds == y)


if __name__ == "__main__":
    np.random.seed(42)

    # linearly separable data
    X0 = np.random.randn(50, 2) + np.array([2, 2])
    X1 = np.random.randn(50, 2) + np.array([6, 6])

    X = np.vstack([X0, X1])
    y = np.array([-1]*50 + [1]*50)

    # shuffle
    idx = np.random.permutation(100)
    X, y = X[idx], y[idx]

    # split
    split = 80
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = SVM(lr=0.001, epochs=1000, lambda_param=0.01)
    model.fit(X_train, y_train)

    # evaluate
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"\ntrain accuracy: {train_acc:.4f}")
    print(f"test accuracy: {test_acc:.4f}")

    # decision boundary info
    print(f"\nweight vector: {model.w}")
    print(f"bias: {model.b:.4f}")
    print(f"decision boundary: {model.w[0]:.4f}*x1 + {model.w[1]:.4f}*x2 + {model.b:.4f} = 0")

    # TODO: implement kernel SVM (RBF, polynomial)
    # TODO: SMO algorithm for proper SVM optimization
    # TODO: multi-class support (one-vs-one or one-vs-all)