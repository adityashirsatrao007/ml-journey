the classic ML algorithms, all implemented from scratch using only numpy. no sklearn allowed. each one has the math explained and what went wrong during implementation. building these taught me more than any textbook.

## algorithms

| # | algorithm | folder |
|---|-----------|--------|
| 1 | linear regression | 01_linear_regression_from_scratch/ |
| 2 | logistic regression | 02_logistic_regression_from_scratch/ |
| 3 | k-nearest neighbors | 03_knn_from_scratch/ |
| 4 | naive bayes | 04_naive_bayes_from_scratch/ |
| 5 | decision tree | 05_decision_tree_from_scratch/ |
| 6 | random forest | 06_random_forest_from_scratch/ |
| 7 | support vector machine | 07_svm_from_scratch/ |
| 8 | gradient boosting | 08_gradient_boosting_from_scratch/ |

## requirements

just numpy. that's it.

```bash
pip install numpy
```

## how to run

```bash
cd 01_linear_regression_from_scratch
python linear_regression.py
```

## why

because wrapping `sklearn.linear_model.LinearRegression()` teaches you nothing. implementing gradient descent at 2am while your loss is NaN teaches you everything.