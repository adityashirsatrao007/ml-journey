## naive bayes from scratch

probabilistic classifier based on bayes' theorem with the "naive" assumption that features are independent.

### the math

```
bayes' theorem: P(C_k | x) = P(x | C_k) * P(C_k) / P(x)

naive assumption: features are independent given the class
  P(x | C_k) = Π P(x_i | C_k)

gaussian likelihood: P(x_i | C_k) = N(x_i; μ_k, σ²_k)
  = (1/√(2πσ²)) * exp(-(x-μ)²/(2σ²))

using log probs (avoids underflow):
  log P(C_k | x) = log P(C_k) + Σ log P(x_i | C_k)
```

### what i learned

- "naive" means we assume features are independent. rarely true but works surprisingly well
- log probabilities are essential — multiplying many small numbers gives underflow
- gaussian assumption means we just need mean and variance per feature per class
- training is just computing statistics. super fast.
- the epsilon in variance prevents division by zero when a feature has zero variance

### what went wrong

- forgot to add epsilon to variance. got division by zero on one feature
- initially used regular probabilities instead of log probs. for 20 features, prob was ~1e-45. underflow city.
- didn't realize predict returns the class labels, not probabilities. had to add predict_proba separately