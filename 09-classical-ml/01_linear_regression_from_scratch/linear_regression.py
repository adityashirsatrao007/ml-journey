import numpy as np

class LinearRegression:
    """
    linear regression using gradient descent.

    math:
        hypothesis: h(x) = w*x + b
        MSE loss:   L = (1/n) * sum((y_pred - y)^2)
        gradients:  dw = (2/n) * sum((y_pred - y) * x)
                    db = (2/n) * sum(y_pred - y)
        update:     w = w - lr * dw
                    b = b - lr * db
    """

    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = None
        self.losses = []

    def fit(self, X, y):
        n_samples = X.shape[0]

        # init params to zeros (or should i use random? hmm)
        self.w = 0.0
        self.b = 0.0

        for epoch in range(self.epochs):
            # forward pass
            y_pred = self.w * X + self.b

            # compute MSE loss
            loss = np.mean((y_pred - y) ** 2)
            self.losses.append(loss)

            # compute gradients
            # dL/dw = (2/n) * sum((y_pred - y) * x)
            dw = (2 / n_samples) * np.sum((y_pred - y) * X)
            db = (2 / n_samples) * np.sum(y_pred - y)

            # update params
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # debug: print every 200 epochs
            if epoch % 200 == 0:
                print(f"epoch {epoch}: loss = {loss:.6f}, w = {self.w:.4f}, b = {self.b:.4f}")

        # TODO: add learning rate scheduling
        # TODO: add early stopping

    def predict(self, X):
        return self.w * X + self.b


if __name__ == "__main__":
    # generate some noisy data
    np.random.seed(42)
    X = 2 * np.random.rand(100, 1).flatten()
    y = 4 + 3 * X + np.random.randn(100) * 0.5  # y = 4 + 3x + noise

    # train
    model = LinearRegression(lr=0.1, epochs=1000)
    model.fit(X, y)

    print(f"\nlearned params: w = {model.w:.4f}, b = {model.b:.4f}")
    print(f"expected: w ≈ 3.0, b ≈ 4.0")

    # predict on some test points
    X_test = np.array([0, 1, 2, 3])
    preds = model.predict(X_test)
    print(f"\npredictions:")
    for x, p in zip(X_test, preds):
        print(f"  x={x} -> y={p:.4f}")

    # compute R^2 score (rough)
    y_mean = np.mean(y)
    y_pred_all = model.predict(X)
    ss_res = np.sum((y - y_pred_all) ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    print(f"\nR^2 score: {r2:.4f}")

    # TODO: plot the loss curve (matplotlib not installed on this machine)
    # plt.plot(model.losses)
    # plt.show()