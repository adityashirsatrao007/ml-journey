## k-nearest neighbors from scratch

the simplest classifier. no training, just store data and vote based on nearest neighbors.

### the math

```
euclidean distance: d(p, q) = √(Σ(p_i - q_i)²)

prediction: find k closest training points, return most common label
```

that's it. there's no "learning" — it's purely instance-based.

### what i learned

- knn is a "lazy learner" — no training phase at all
- euclidean distance is just the L2 norm.曼哈顿 distance is L1.
- k=1 overfits, k=n underfits. need to pick k by cross-validation
- distance is expensive to compute — O(n*d) per prediction
- feature scaling matters A LOT for distance-based methods

### what went wrong

- forgot to convert Counter result to int. got numpy array instead of label
- first implementation computed distances wrong — was using (x1-x2)^2 but forgot np.sqrt. still worked for ranking but distances were squared
- k=1 gives 100% train accuracy but terrible test accuracy. classic overfitting