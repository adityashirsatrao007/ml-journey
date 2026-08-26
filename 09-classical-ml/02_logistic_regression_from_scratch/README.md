## logistic regression from scratch

despite the name, it's a classifier. uses sigmoid to squash outputs to [0, 1] and minimizes binary cross-entropy.

### the math

```
sigmoid:     σ(z) = 1 / (1 + e^(-z))

hypothesis:  h(x) = σ(w·x + b)

BCE loss:    L = -(1/n) * Σ[y_i·log(h_i) + (1-y_i)·log(1-h_i)]

gradient:    dw = (1/n) * Xᵀ(h - y)
             db = (1/n) * Σ(h - y)
```

### what i learned

- sigmoid squashes any real number to (0, 1) — perfect for probabilities
- BCE loss is just negative log likelihood for binary classification
- the gradient of BCE + sigmoid simplifies to just `(predicted - actual)`. beautiful.
- need to clip sigmoid output to avoid log(0) = -inf

### what went wrong

- forgot the epsilon in log(). got -inf. training exploded instantly
- sigmoid can overflow for large negative z. had to add np.clip
- initially used MSE loss with sigmoid. doesn't work well — BCE is way better for classification