import numpy as np

class LogisticRegression:
    """
    binary logistic regression with gradient descent.

    math:
        sigmoid:    σ(z) = 1 / (1 + e^(-z))
        hypothesis: h(x) = σ(w·x + b)
        BCE loss:   L = -(1/n) * Σ[y*log(h) + (1-y)*log(1-h)]
        gradient:   dw = (1/n) * X.T @ (h - y)
                    db = (1/n) * sum(h - y)
    """

    def __init__(self, lr=0.1, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.losses = []

    def sigmoid(self, z):
        # clipping to avoid overflow in exp
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # init params
        self.weights = np.zeros(n_features)
        self.bias = 0

        for epoch in range(self.epochs):
            # forward
            linear = X @ self.weights + self.bias
            y_pred = self.sigmoid(linear)

            # BCE loss
            # L = -(1/n) * sum(y*log(p) + (1-y)*log(1-p))
            eps = 1e-15  # tiny number to avoid log(0)
            loss = -np.mean(y * np.log(y_pred + eps) + (1 - y) * np.log(1 - y_pred + eps))
            self.losses.append(loss)

            # gradients
            error = y_pred - y  # shape: (n_samples,)
            dw = (1 / n_samples) * (X.T @ error)
            db = (1 / n_samples) * np.sum(error)

            # update
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            if epoch % 200 == 0:
                acc = np.mean((y_pred >= 0.5).astype(int) == y)
                print(f"epoch {epoch}: loss = {loss:.6f}, acc = {acc:.4f}")

        # TODO: add L2 regularization
        # TODO: multiclass support (softmax)

    def predict_proba(self, X):
        linear = X @ self.weights + self.bias
        return self.sigmoid(linear)

    def predict(self, X):
        probs = self.predict_proba(X)
        return (probs >= 0.5).astype(int)


if __name__ == "__main__":
    # generate 2-class data
    np.random.seed(42)

    # class 0: centered at (0, 0)
    X0 = np.random.randn(50, 2) + np.array([0, 0])
    # class 1: centered at (3, 3)
    X1 = np.random.randn(50, 2) + np.array([3, 3])

    X = np.vstack([X0, X1])
    y = np.array([0]*50 + [1]*50)

    # shuffle
    idx = np.random.permutation(100)
    X, y = X[idx], y[idx]

    # train/test split (80/20)
    split = 80
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = LogisticRegression(lr=0.1, epochs=1000)
    model.fit(X_train, y_train)

    # evaluate
    preds = model.predict(X_test)
    acc = np.mean(preds == y_test)
    print(f"\ntest accuracy: {acc:.4f} ({int(acc*len(y_test))}/{len(y_test)})")

    # debug: show some predictions
    print("\nsample predictions:")
    for i in range(5):
        prob = model.predict_proba(X_test[i:i+1])[0]
        print(f"  true={y_test[i]}, pred={preds[i]}, prob={prob:.4f}")