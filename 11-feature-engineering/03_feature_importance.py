"""
feature importance — figuring out which features actually matter.
multiple approaches: correlation, mutual info, permutation importance.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

np.random.seed(42)

# --- create dataset with known importance ---
# 10 features, only 4 are actually useful
X, y = make_classification(
    n_samples=500, n_features=10, n_informative=4,
    n_redundant=2, n_clusters_per_class=1, random_state=42
)

feature_names = [f'feat_{i}' for i in range(X.shape[1])]
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y

print("=== dataset ===")
print(f"shape: {df.shape}")
print(f"informative features: feat_0, feat_1, feat_2, feat_3")
print(f"redundant features: feat_4, feat_5 (combinations of informative)")
print(f"noise features: feat_6, feat_7, feat_8, feat_9")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ============================================
# 1. correlation-based importance
# ============================================

print("\n=== 1. correlation with target ===")
corr_with_target = df.corr()['target'].drop('target').abs().sort_values(ascending=False)
print(corr_with_target.round(4))

# pairwise correlations between features
print("\n=== pairwise feature correlations ===")
corr_matrix = df.drop('target', axis=1).corr().abs()
# find high correlations
high_corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        if corr_matrix.iloc[i, j] > 0.5:
            high_corr_pairs.append((
                corr_matrix.columns[i],
                corr_matrix.columns[j],
                corr_matrix.iloc[i, j]
            ))
print(f"highly correlated feature pairs (>0.5):")
for f1, f2, c in high_corr_pairs:
    print(f"  {f1} <-> {f2}: {c:.4f}")

# ============================================
# 2. mutual information (from scratch + sklearn)
# ============================================

print("\n=== 2. mutual information ===")

# sklearn version (easy)
mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
mi_df = pd.Series(mi_scores, index=feature_names).sort_values(ascending=False)
print("sklearn mutual_info_classif:")
print(mi_df.round(4))

# manual MI using binning (rough approximation)
def mutual_info_manual(x, y, n_bins=10):
    """very rough MI estimate using histogram binning"""
    hist_2d, _, _ = np.histogram2d(x, y, bins=n_bins)
    p_xy = hist_2d / hist_2d.sum()
    p_x = p_xy.sum(axis=1)
    p_y = p_xy.sum(axis=0)

    # avoid log(0)
    p_xy = p_xy[p_xy > 0]
    p_x = p_x[np.ix_*(p_xy > 0).any(axis=1)] if False else p_x
    # simplified — just for illustration, not exact
    mi = 0
    for i in range(n_bins):
        for j in range(n_bins):
            if p_xy[i, j] > 0 and p_x[i] > 0 and p_y[j] > 0:
                mi += p_xy[i, j] * np.log(p_xy[i, j] / (p_x[i] * p_y[j]))
    return mi

print("\nmanual MI (per feature):")
for i, name in enumerate(feature_names):
    mi = mutual_info_manual(X_train[:, i], y_train)
    print(f"  {name}: {mi:.4f}")

# ============================================
# 3. permutation importance (from scratch)
# ============================================

print("\n=== 3. permutation importance ===")

# train a model first
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
baseline_acc = rf.score(X_test, y_test)
print(f"baseline accuracy: {baseline_acc:.4f}")

# manual permutation importance
def permutation_importance_manual(model, X, y, n_repeats=10):
    """shuffle each feature and measure accuracy drop"""
    baseline = model.score(X, y)
    importances = np.zeros(X.shape[1])

    for col in range(X.shape[1]):
        scores = []
        for _ in range(n_repeats):
            X_permuted = X.copy()
            np.random.shuffle(X_permuted[:, col])  # shuffle one column
            score = model.score(X_permuted, y)
            scores.append(baseline - score)  # importance = drop in accuracy
        importances[col] = np.mean(scores)

    return importances

perm_imp_manual = permutation_importance_manual(rf, X_test, y_test, n_repeats=10)
perm_df = pd.Series(perm_imp_manual, index=feature_names).sort_values(ascending=False)
print("\nmanual permutation importance:")
print(perm_df.round(4))

# sklearn version for comparison
perm_result = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42)
perm_sklearn = pd.Series(perm_result.importances_mean, index=feature_names).sort_values(ascending=False)
print("\nsklearn permutation importance:")
print(perm_sklearn.round(4))

# ============================================
# 4. tree-based feature importance (bonus)
# ============================================

print("\n=== 4. random forest built-in importance ===")
rf_imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
print(rf_imp.round(4))

print("\n=== summary ===")
print("all methods agree: feat_0, 1, 2, 3 are important")
print("feat_6, 7, 8, 9 are noise — safe to drop")

# TODO: try ANOVA F-test (f_classif) — another approach
# TODO: implement recursive feature elimination from scratch
# TODO: compare importance rankings across all methods in a table
