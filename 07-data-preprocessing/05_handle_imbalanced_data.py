import pandas as pd
import numpy as np
from collections import Counter

# imbalanced data: 90% class 0, 10% class 1
np.random.seed(42)
n = 200
data = {
    'feature1': np.random.randn(n) * 10 + 50,
    'feature2': np.random.randn(n) * 5 + 20,
    'target': [0] * 180 + [1] * 20  # heavily imbalanced
}
df = pd.DataFrame(data)
np.random.shuffle(df['target'].values)

X = df[['feature1', 'feature2']]
y = df['target']

print("=== imbalanced data ===")
print(f"class distribution: {Counter(y)}")
print(f"ratio: {Counter(y)[0]/Counter(y)[1]:.1f}:1")

# ---- method 1: random undersampling ----
print("\n--- undersampling ---")
def undersample(X, y):
    # find minority class size
    class_counts = Counter(y)
    minority_class = min(class_counts, key=class_counts.get)
    minority_size = class_counts[minority_class]
    
    # sample equally from each class
    indices = []
    for cls in class_counts:
        cls_idx = y[y == cls].index
        sampled = np.random.choice(cls_idx, size=minority_size, replace=False)
        indices.extend(sampled)
    
    return X.loc[indices], y.loc[indices]

X_under, y_under = undersample(X, y)
print(f"after undersampling: {Counter(y_under)}")
print(f"size: {len(X_under)} (was {len(X)})")
# problem: throwing away data, might lose important patterns

# ---- method 2: random oversampling ----
print("\n--- oversampling ---")
def oversample(X, y):
    class_counts = Counter(y)
    majority_class = max(class_counts, key=class_counts.get)
    majority_size = class_counts[majority_class]
    
    indices = []
    for cls in class_counts:
        cls_idx = y[y == cls].index
        sampled = np.random.choice(cls_idx, size=majority_size, replace=True)
        indices.extend(sampled)
    
    return X.loc[indices], y.loc[indices]

X_over, y_over = oversample(X, y)
print(f"after oversampling: {Counter(y_over)}")
print(f"size: {len(X_over)} (was {len(X)})")
# problem: duplicates can cause overfitting

# ---- method 3: SMOTE concept (simplified) ----
print("\n--- SMOTE concept ---")
print("SMOTE = Synthetic Minority Over-sampling Technique")
print("instead of duplicating, it creates NEW synthetic samples")
print("by interpolating between existing minority samples")

def simple_smote(X, y, target_count=None):
    """simplified SMOTE - just shows the idea"""
    minority_class = 1
    minority_mask = y == minority_class
    X_minority = X[minority_mask]
    
    if target_count is None:
        target_count = Counter(y)[0]  # match majority
    
    n_to_generate = target_count - len(X_minority)
    synthetic_samples = []
    
    for _ in range(n_to_generate):
        # pick a random minority sample
        idx = np.random.choice(X_minority.index)
        sample = X_minority.loc[idx].values
        
        # pick a random neighbor
        neighbor_idx = np.random.choice(X_minority.index)
        neighbor = X_minority.loc[neighbor_idx].values
        
        # interpolate
        alpha = np.random.random()
        synthetic = sample + alpha * (neighbor - sample)
        synthetic_samples.append(synthetic)
    
    X_synth = pd.DataFrame(synthetic_samples, columns=X.columns)
    X_smote = pd.concat([X, X_synth], ignore_index=True)
    y_smote = pd.concat([y, pd.Series([minority_class] * n_to_generate)], ignore_index=True)
    
    return X_smote, y_smote

X_smote, y_smote = simple_smote(X, y)
print(f"after SMOTE: {Counter(y_smote)}")

# ---- method 4: class weights (in model, not data) ----
print("\n--- class weights ---")
print("instead of changing data, tell the model to care more about minority class")
print("most sklearn models have class_weight='balanced' parameter")
print("example: LogisticRegression(class_weight='balanced')")
print(f"\nweight formula: n_samples / (n_classes * n_samples_per_class)")
total = len(y)
weight_0 = total / (2 * Counter(y)[0])
weight_1 = total / (2 * Counter(y)[1])
print(f"class 0 weight: {weight_0:.3f}")
print(f"class 1 weight: {weight_1:.3f}")

# ---- method 5: combined approach ----
print("\n--- practical tips ---")
print("1. try class_weight='balanced' first (easiest, no data change)")
print("2. if still bad, try mild undersampling of majority class")
print("3. SMOTE works but be careful of overfitting")
print("4. never oversample test set - only training set!")
print("5. consider if the imbalance is actually a problem")
print("   (if 99% of emails are not spam, maybe that's just reality)")

# ---- what NOT to do ----
print("\n--- what NOT to do ---")
print("- don't oversample before train/test split → data leak")
print("- don't undersample too aggressively → lose too much data")
print("- don't use SMOTE on test set → only on training set")
print("- don't ignore the problem entirely if minority class is important")

# TODO: try imbalanced-learn library (pip install imbalanced-learn)
# TODO: experiment with different SMOTE variants (BorderlineSMOTE, ADASYN)
# TODO: try Tomek links for cleaning after oversampling
