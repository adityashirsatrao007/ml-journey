import numpy as np

class GaussianNaiveBayes:
    """
    gaussian naive bayes classifier.

    math:
        prior:       P(C_k) = N_k / N
        likelihood:  P(x_i | C_k) = N(x_i; μ_k, σ²_k)   (gaussian)
        posterior:   P(C_k | x) ∝ P(C_k) * Π P(x_i | C_k)

        using log probs to avoid underflow:
        log P(C_k | x) = log P(C_k) + Σ log P(x_i | C_k)

        gaussian pdf: P(x | μ, σ²) = (1/√(2πσ²)) * exp(-(x-μ)²/(2σ²))
    """

    def __init__(self):
        self.classes = None
        self.priors = {}      # P(C_k)
        self.means = {}       # μ_k per class per feature
        self.variances = {}   # σ²_k per class per feature

    def fit(self, X, y):
        self.classes = np.unique(y)
        n_samples = X.shape[0]

        for c in self.classes:
            X_c = X[y == c]

            # prior probability
            self.priors[c] = X_c.shape[0] / n_samples

            # mean and variance for each feature
            # adding small epsilon to variance to avoid division by zero
            self.means[c] = X_c.mean(axis=0)
            self.variances[c] = X_c.var(axis=0) + 1e-9  # TODO: tune this epsilon

        print(f"trained on {n_samples} samples, {len(self.classes)} classes")
        for c in self.classes:
            print(f"  class {c}: prior={self.priors[c]:.3f}, mean={self.means[c]}, var={self.variances[c]}")

    def _gaussian_likelihood(self, x, mean, var):
        # P(x | μ, σ²) = (1/√(2πσ²)) * exp(-(x-μ)²/(2σ²))
        coeff = 1 / np.sqrt(2 * np.pi * var)
        exponent = np.exp(-(x - mean) ** 2 / (2 * var))
        return coeff * exponent

    def _log_posterior(self, x, c):
        # log P(C_k | x) = log P(C_k) + Σ log P(x_i | C_k)
        log_prior = np.log(self.priors[c])

        # sum of log likelihoods for each feature
        log_likelihood = np.sum(np.log(self._gaussian_likelihood(x, self.means[c], self.variances[c])))

        return log_prior + log_likelihood

    def predict(self, X):
        predictions = []
        for x in X:
            posteriors = []
            for c in self.classes:
                log_post = self._log_posterior(x, c)
                posteriors.append(log_post)

            # class with highest log posterior
            pred_class = self.classes[np.argmax(posteriors)]
            predictions.append(pred_class)

        return np.array(predictions)

    def score(self, X, y):
        preds = self.predict(X)
        return np.mean(preds == y)


if __name__ == "__main__":
    np.random.seed(42)

    # 3 classes, 4 features
    # class 0
    X0 = np.random.randn(40, 4) * 1.0 + np.array([0, 0, 0, 0])
    # class 1
    X1 = np.random.randn(40, 4) * 1.5 + np.array([5, 5, 2, 2])
    # class 2
    X2 = np.random.randn(40, 4) * 0.8 + np.array([2, 8, 5, 1])

    X = np.vstack([X0, X1, X2])
    y = np.array([0]*40 + [1]*40 + [2]*40)

    # shuffle
    idx = np.random.permutation(120)
    X, y = X[idx], y[idx]

    # split
    split = 96
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print(f"\ntest accuracy: {acc:.4f}")

    # show some predictions
    preds = model.predict(X_test[:5])
    print("\nsample predictions:")
    for i in range(5):
        print(f"  true={y_test[i]}, pred={preds[i]}")

    # TODO: add laplace smoothing for categorical features
    # TODO: implement multinomial naive bayes for text classification