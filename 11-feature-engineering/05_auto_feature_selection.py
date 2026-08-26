"""
automated feature selection — forward, backward, and threshold-based.
when you have 100 features and don't know which ones matter.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.feature_selection import SelectKBest, f_classif

np.random.seed(42)

# --- create dataset ---
# 15 features, only 5 are useful
X, y = make_classification(
    n_samples=400, n_features=15, n_informative=5,
    n_redundant=3, n_clusters_per_class=1, random_state=42
)

feature_names = [f'feat_{i}' for i in range(X.shape[1])]
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y

print("=== dataset ===")
print(f"shape: {df.shape}")
print(f"informative: feat_0 to feat_4")
print(f"redundant: feat_5 to feat_7")
print(f"noise: feat_8 to feat_14")

# helper: evaluate a feature set
def evaluate_features(X_sub, y, feature_subset):
    """cross-val accuracy with given features"""
    if len(feature_subset) == 0:
        return 0.0
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    return cross_val_score(model, X_sub, y, cv=5).mean()

# ============================================
# 1. correlation threshold — drop highly correlated
# ============================================

print("\n=== 1. correlation threshold ===")

corr_matrix = df.drop('target', axis=1).corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# find features to drop (correlation > 0.8)
threshold = 0.8
to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
kept_features = [f for f in feature_names if f not in to_drop]

print(f"threshold: {threshold}")
print(f"dropping {len(to_drop)} features: {to_drop}")
print(f"keeping {len(kept_features)} features: {kept_features}")

# evaluate
acc_before = evaluate_features(X, y, feature_names)
X_kept = df[kept_features].values
acc_after = evaluate_features(X_kept, y, kept_features)
print(f"accuracy before: {acc_before:.4f}")
print(f"accuracy after: {acc_after:.4f}")

# ============================================
# 2. forward selection (greedy, from scratch)
# ============================================

print("\n=== 2. forward selection ===")

def forward_selection(X, y, feature_names, n_features_to_select=5):
    """
    start with nothing, add best feature one at a time.
    greedy — doesn't revisit past choices.
    """
    selected = []
    remaining = list(range(X.shape[1]))
    history = []

    for step in range(n_features_to_select):
        best_score = -1
        best_feat = None

        for feat in remaining:
            trial = selected + [feat]
            score = evaluate_features(X[:, trial], y, [feature_names[i] for i in trial])
            if score > best_score:
                best_score = score
                best_feat = feat

        selected.append(best_feat)
        remaining.remove(best_feat)
        history.append({
            'step': step + 1,
            'added': feature_names[best_feat],
            'score': best_score,
            'features': [feature_names[i] for i in selected]
        })
        print(f"  step {step+1}: added {feature_names[best_feat]}, score={best_score:.4f}")

    return selected, history

selected_fwd, history_fwd = forward_selection(X, y, feature_names, n_features_to_select=8)
print(f"\nforward selection chose: {[feature_names[i] for i in selected_fwd]}")

# ============================================
# 3. backward elimination (greedy, from scratch)
# ============================================

print("\n=== 3. backward elimination ===")

def backward_elimination(X, y, feature_names, n_features_to_keep=5):
    """
    start with everything, remove worst feature one at a time.
    """
    selected = list(range(X.shape[1]))
    history = []

    while len(selected) > n_features_to_keep:
        worst_score = float('inf')
        worst_feat = None

        for feat in selected:
            trial = [f for f in selected if f != feat]
            score = evaluate_features(X[:, trial], y, [feature_names[i] for i in trial])
            if score < worst_score:
                worst_score = score
                worst_feat = feat

        selected.remove(worst_feat)
        history.append({
            'removed': feature_names[worst_feat],
            'score': worst_score,
            'remaining': len(selected)
        })
        print(f"  removed {feature_names[worst_feat]}, score after={worst_score:.4f}, remaining={len(selected)}")

    return selected, history

selected_bwd, history_bwd = backward_elimination(X, y, feature_names, n_features_to_keep=8)
print(f"\nbackward elimination kept: {[feature_names[i] for i in selected_bwd]}")

# ============================================
# 4. SelectKBest (sklearn — the easy way)
# ============================================

print("\n=== 4. SelectKBest (sklearn) ===")

selector = SelectKBest(f_classif, k=8)
X_kbest = selector.fit_transform(X, y)
mask = selector.get_support()
selected_kbest = [feature_names[i] for i, m in enumerate(mask) if m]
scores_kbest = selector.scores_

print("feature scores (ANOVA F):")
for name, score in sorted(zip(feature_names, scores_kbest), key=lambda x: -x[1]):
    marker = " <-- selected" if name in selected_kbest else ""
    print(f"  {name}: {score:.2f}{marker}")

acc_kbest = evaluate_features(X_kbest, y, selected_kbest)
print(f"\nSelectKBest accuracy: {acc_kbest:.4f}")

# ============================================
# 5. comparison
# ============================================

print("\n=== comparison ===")
print(f"all features (15): {evaluate_features(X, y, feature_names):.4f}")
print(f"forward selection (8): {evaluate_features(X[:, selected_fwd], y, [feature_names[i] for i in selected_fwd]):.4f}")
print(f"backward elimination (8): {evaluate_features(X[:, selected_bwd], y, [feature_names[i] for i in selected_bwd]):.4f}")
print(f"SelectKBest (8): {acc_kbest:.4f}")

# agreement between methods
fwd_set = set([feature_names[i] for i in selected_fwd])
bwd_set = set([feature_names[i] for i in selected_bwd])
kbest_set = set(selected_kbest)
print(f"\nall 3 agree on: {fwd_set & bwd_set & kbest_set}")

# TODO: implement recursive feature elimination (RFE) from scratch
# TODO: try Boruta feature selection (shadow features approach)
# TODO: add stability selection — run forward selection on bootstrap samples
