import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# sample data
np.random.seed(42)
n = 100
data = {
    'feature1': np.random.randn(n) * 10 + 50,
    'feature2': np.random.randn(n) * 5 + 20,
    'feature3': np.random.uniform(0, 100, n),
    'target': np.random.choice([0, 1], size=n, p=[0.7, 0.3])  # imbalanced
}

df = pd.DataFrame(data)
X = df[['feature1', 'feature2', 'feature3']]
y = df['target']

print(f"total samples: {len(df)}")
print(f"target distribution:\n{y.value_counts()}")

# ---- method 1: sklearn train_test_split ----
print("\n--- sklearn train_test_split ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"train: {len(X_train)}, test: {len(X_test)}")
print(f"train target dist:\n{y_train.value_counts()}")
print(f"test target dist:\n{y_test.value_counts()}")

# ---- random_state matters ----
print("\n--- random_state matters ---")
split1 = train_test_split(X, y, test_size=0.2, random_state=42)
split2 = train_test_split(X, y, test_size=0.2, random_state=123)
split3 = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"split1 test indices: {split1[1].index.tolist()[:5]}...")
print(f"split2 test indices: {split2[1].index.tolist()[:5]}...")
print(f"split3 test indices (same seed): {split3[1].index.tolist()[:5]}...")
# split1 and split3 should be identical, split2 different
# ALWAYS set random_state for reproducibility

# ---- method 2: stratified split ----
print("\n--- stratified split ---")
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"original: {y.value_counts(normalize=True).to_dict()}")
print(f"train:    {y_train_s.value_counts(normalize=True).to_dict()}")
print(f"test:     {y_test_s.value_counts(normalize=True).to_dict()}")
# stratify keeps the same proportion of classes in train and test
# ALWAYS stratify when you have imbalanced classes

# ---- method 3: manual train test split ----
print("\n--- manual split ---")
def manual_train_test_split(X, y, test_size=0.2, random_state=None):
    if random_state:
        np.random.seed(random_state)
    
    n_samples = len(X)
    n_test = int(n_samples * test_size)
    
    # shuffle indices
    indices = np.random.permutation(n_samples)
    
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    
    # assuming X is a numpy array or pandas DataFrame
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

X_tr, X_te, y_tr, y_te = manual_train_test_split(X, y, test_size=0.2, random_state=42)
print(f"manual split - train: {len(X_tr)}, test: {len(X_te)}")

# ---- method 4: manual stratified split ----
print("\n--- manual stratified split ---")
def stratified_manual_split(X, y, test_size=0.2, random_state=None):
    if random_state:
        np.random.seed(random_state)
    
    train_idx = []
    test_idx = []
    
    for class_label in y.unique():
        class_indices = y[y == class_label].index.tolist()
        np.random.shuffle(class_indices)
        
        n_test = int(len(class_indices) * test_size)
        test_idx.extend(class_indices[:n_test])
        train_idx.extend(class_indices[n_test:])
    
    return X.loc[train_idx], X.loc[test_idx], y.loc[train_idx], y.loc[test_idx]

X_str, X_ste, y_str, y_ste = stratified_manual_split(X, y, test_size=0.2, random_state=42)
print(f"stratified manual - train class dist: {y_str.value_counts(normalize=True).to_dict()}")

# ---- train/val/test split (3-way) ----
print("\n--- 3-way split (train/val/test) ---")
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
# 0.25 of 0.8 = 0.2, so final split is 60/20/20
print(f"train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

# ---- common mistakes ----
print("\n--- common mistakes ---")
print("1. not setting random_state → results not reproducible")
print("2. not stratifying with imbalanced data → test set might have 0 samples of rare class")
print("3. fitting scaler/encoder BEFORE splitting → data leak!")
print("4. shuffling time series data → always use chronological split for time series")

# TODO: implement time series split (no shuffle, use past to predict future)
# TODO: look into GroupKFold for grouped data (same user in train and test = leak)
