## decision tree from scratch

recursive partitioning of feature space using information gain (entropy-based splitting).

### the math

```
entropy:      H(S) = -Σ p_i · log₂(p_i)

              where p_i = proportion of class i in set S

information gain: IG(S, A) = H(S) - Σ (|Sᵥ|/|S|) · H(Sᵥ)

              Sᵥ = subset of S where feature A has value v
```

### what i learned

- trees are just nested if-else statements. that's literally it.
- entropy measures impurity — 0 means pure, 1 means 50/50 split
- information gain = how much entropy decreases after a split
- greedy search: pick the best split at each node (not globally optimal but fast)
- max_depth controls overfitting — deeper trees memorize training data

### what went wrong

- had a typo: `self熵` instead of `self.entropy`. python doesn't like chinese characters apparently
- initially tried to use all thresholds. too slow. using unique values is way faster
- trees overfit like crazy without max_depth限制. train accuracy 100%, test accuracy 60%
- forgot to handle the case where no good split exists (gain <= 0). infinite recursion oops