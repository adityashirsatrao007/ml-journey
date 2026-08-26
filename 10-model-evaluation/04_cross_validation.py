# cross-validation — because evaluating on a single train/test split is risky
# what if your test set was just easy? or hard?

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

def kfold_manual(X, y, n_splits=5, shuffle=True, random_state=42):
    """manual k-fold: split into n folds, train on n-1, test on 1, rotate."""
    n = len(X)
    indices = np.arange(n)
    if shuffle:
        rng = np.random.RandomState(random_state)
        rng.shuffle(indices)

    fold_size = n // n_splits
    scores = []

    for i in range(n_splits):
        test_idx = indices[i*fold_size : (i+1)*fold_size]
        train_idx = np.concatenate([indices[:i*fold_size], indices[(i+1)*fold_size:]])
        model = LogisticRegression(max_iter=200)
        model.fit(X[train_idx], y[train_idx])
        scores.append(model.score(X[test_idx], y[test_idx]))

    return np.array(scores)

def stratified_kfold_manual(X, y, n_splits=5, random_state=42):
    """stratified k-fold — keeps class proportions same in each fold."""
    rng = np.random.RandomState(random_state)
    fold_indices = [[] for _ in range(n_splits)]

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        for i, idx in enumerate(cls_idx):
            fold_indices[i % n_splits].append(idx)

    scores = []
    for i in range(n_splits):
        test_idx = np.array(fold_indices[i])
        train_idx = np.concatenate([np.array(fold_indices[j]) for j in range(n_splits) if j != i])
        model = LogisticRegression(max_iter=200)
        model.fit(X[train_idx], y[train_idx])
        scores.append(model.score(X[test_idx], y[test_idx]))

    return np.array(scores)

# --- create a slightly imbalanced dataset ---
X, y = make_classification(n_samples=500, n_features=10, n_informative=5,
                           weights=[0.7, 0.3], random_state=42)
print(f"Dataset: {len(y)} samples, {np.sum(y==0)} class 0, {np.sum(y==1)} class 1\n")

print("=== Regular K-Fold ===")
scores_kf = kfold_manual(X, y, n_splits=5)
print(f"Fold accuracies: {scores_kf.round(3)}")
print(f"Mean: {scores_kf.mean():.3f} (+/- {scores_kf.std():.3f})")

print("\n=== Stratified K-Fold ===")
scores_st = stratified_kfold_manual(X, y, n_splits=5)
print(f"Fold accuracies: {scores_st.round(3)}")
print(f"Mean: {scores_st.mean():.3f} (+/- {scores_st.std():.3f})")

print("\n=== sklearn StratifiedKFold ===")
scores_skl = cross_val_score(LogisticRegression(max_iter=200), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
print(f"Fold accuracies: {scores_skl.round(3)}")
print(f"Mean: {scores_skl.mean():.3f} (+/- {scores_skl.std():.3f})")

# TODO: add Leave-One-Out cross-validation for tiny datasets
# TODO: add time series cross-validation (no shuffling, expanding window)
