"""
polynomial features — creating interaction and higher-order terms.
sometimes a linear model just needs a little nudge into non-linearity.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

np.random.seed(42)

# --- create some non-linear data ---
# y = x1^2 + x2^2 + x1*x2 + noise
n = 300
X = np.random.uniform(-3, 3, (n, 2))
y = X[:, 0]**2 + X[:, 1]**2 + X[:, 0]*X[:, 1] + np.random.normal(0, 0.5, n)

df = pd.DataFrame(X, columns=['x1', 'x2'])
df['y'] = y
print("=== raw data (first 5 rows) ===")
print(df.head())
print(f"true relationship: y = x1^2 + x2^2 + x1*x2 + noise")

# ============================================
# 1. manual polynomial features (from scratch)
# ============================================

def create_poly_features_manual(X, degree=2):
    """
    manually create polynomial features.
    for 2 features and degree 2:
    [x1, x2] -> [1, x1, x2, x1^2, x1*x2, x2^2]
    """
    n_samples = X.shape[0]
    n_features = X.shape[1]

    # start with bias term
    features = [np.ones(n_samples)]

    # original features
    for i in range(n_features):
        features.append(X[:, i])

    # degree 2: squares and interactions
    if degree >= 2:
        for i in range(n_features):
            features.append(X[:, i] ** 2)
        for i in range(n_features):
            for j in range(i + 1, n_features):
                features.append(X[:, i] * X[:, j])

    # degree 3: cubes and higher interactions (if needed)
    if degree >= 3:
        for i in range(n_features):
            features.append(X[:, i] ** 3)
        for i in range(n_features):
            for j in range(i, n_features):
                features.append(X[:, i] ** 2 * X[:, j])

    return np.column_stack(features)

X_poly_manual = create_poly_features_manual(X, degree=2)
feature_names_manual = ['1', 'x1', 'x2', 'x1^2', 'x1*x2', 'x2^2']

print(f"\n=== manual polynomial features ===")
print(f"original shape: {X.shape}")
print(f"polynomial shape: {X_poly_manual.shape}")
print(f"feature names: {feature_names_manual}")
print("first sample:", X_poly_manual[0].round(3))

# ============================================
# 2. sklearn PolynomialFeatures (the proper way)
# ============================================

poly = PolynomialFeatures(degree=2, include_bias=True, interaction_only=False)
X_poly_sklearn = poly.fit_transform(X)

print(f"\n=== sklearn polynomial features ===")
print(f"feature names: {poly.get_feature_names_out(['x1', 'x2']).tolist()}")
print("first sample:", X_poly_sklearn[0].round(3))

# check they match
print(f"\nmanual and sklearn match: {np.allclose(X_poly_manual, X_poly_sklearn)}")

# ============================================
# 3. compare linear model with and without poly features
# ============================================

# without poly features — linear model can't capture the relationship
model_plain = LinearRegression()
model_plain.fit(X, y)
y_pred_plain = model_plain.predict(X)
r2_plain = r2_score(y, y_pred_plain)

# with poly features — now it can
model_poly = LinearRegression()
model_poly.fit(X_poly_manual, y)
y_pred_poly = model_poly.predict(X_poly_manual)
r2_poly = r2_score(y, y_pred_poly)

print(f"\n=== model comparison ===")
print(f"linear (no poly):  R^2 = {r2_plain:.4f}")
print(f"linear (with poly): R^2 = {r2_poly:.4f}")
print(f"improvement: {r2_poly - r2_plain:.4f}")

# ============================================
# 4. using it in a pipeline (sklearn style)
# ============================================

pipe = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('linear', LinearRegression())
])
pipe.fit(X, y)
y_pred_pipe = pipe.predict(X)
print(f"\npipeline R^2: {r2_score(y, y_pred_pipe):.4f}")

# ============================================
# interaction-only features
# ============================================

poly_interact = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_interact = poly_interact.fit_transform(X)
print(f"\ninteraction-only features: {poly_interact.get_feature_names_out(['x1', 'x2']).tolist()}")
print(f"shape: {X_interact.shape} (no squares, only x1*x2)")

# TODO: try degree=3 and see how many features you get (curse of dimensionality)
# TODO: add PolynomialFeatures with select K best to keep only useful ones
# TODO: compare with RBF kernel for really non-linear stuff
