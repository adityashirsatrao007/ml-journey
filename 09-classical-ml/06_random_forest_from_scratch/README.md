## random forest from scratch

ensemble of decision trees with bagging + random feature subsampling.

### the math

```
1. bootstrap sample: sample n points with replacement from training data
2. for each tree, at each split:
   - randomly select √(n_features) candidate features
   - find best split among those features only
3. aggregate: majority vote across all trees
```

randomness comes from two sources:
- bootstrap sampling (different data for each tree)
- feature subsampling (different features at each split)

### what i learned

- random forest = bagging + random feature selection
- bagging reduces variance without increasing bias
- feature subsampling decorrelates the trees (otherwise they'd all pick the same splits)
- more trees = better performance, but with diminishing returns
- random forest is pretty hard to overfit

### what went wrong

- first implementation: all trees saw the same data. accuracy was identical to single tree. facepalm.
- forgot to set max_features. trees were identical because they all used all features
- bootstrap sampling: initially used `np.random.choice(n)` without replace=True. that's just a permutation, not bootstrap
- minor: counter.most_common() returns a list, had to index [0][0] twice. confusing.