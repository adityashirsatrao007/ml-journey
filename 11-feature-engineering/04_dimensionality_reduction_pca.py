"""
PCA from scratch — the most important unsupervised technique.
used everywhere: visualization, preprocessing, compression, denoising.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

np.random.seed(42)

# --- load iris dataset (4 features) ---
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

print("=== iris dataset ===")
print(f"shape: {X.shape} (150 samples, 4 features)")
print(f"features: {feature_names}")
print(f"classes: {target_names}")

# standardize — PCA is sensitive to scale!
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================
# 1. PCA from scratch
# ============================================

class PCAFromScratch:
    """
    PCA using eigendecomposition of covariance matrix.
    steps:
        1. standardize data
        2. compute covariance matrix
        3. eigendecomposition
        4. project onto top k eigenvectors
    """

    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components = None
        self.eigenvalues = None
        self.mean = None
        self.explained_variance_ratio = None

    def fit(self, X):
        # step 1: center the data (subtract mean)
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        # step 2: covariance matrix
        # shape: (n_features, n_features)
        cov_matrix = np.cov(X_centered, rowvar=False)
        print(f"\ncovariance matrix shape: {cov_matrix.shape}")
        print("covariance matrix:\n", np.round(cov_matrix, 3))

        # step 3: eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # eigh returns in ascending order — reverse for descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self.eigenvalues = eigenvalues
        self.components = eigenvectors  # each column is a principal component

        # explained variance ratio
        total_var = np.sum(eigenvalues)
        self.explained_variance_ratio = eigenvalues / total_var

        if self.n_components is not None:
            self.components = eigenvectors[:, :self.n_components]
            self.eigenvalues = eigenvalues[:self.n_components]
            self.explained_variance_ratio = self.explained_variance_ratio[:self.n_components]

        return self

    def transform(self, X):
        X_centered = X - self.mean
        return X_centered @ self.components

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

# run our PCA
pca_scratch = PCAFromScratch(n_components=2)
X_pca_scratch = pca_scratch.fit_transform(X_scaled)

print("\n=== PCA from scratch results ===")
print(f"original shape: {X_scaled.shape}")
print(f"reduced shape: {X_pca_scratch.shape}")
print(f"explained variance ratio: {pca_scratch.explained_variance_ratio.round(4)}")
print(f"cumulative variance: {np.cumsum(pca_scratch.explained_variance_ratio).round(4)}")

# ============================================
# 2. sklearn PCA for comparison
# ============================================

pca_sklearn = PCA(n_components=2)
X_pca_sklearn = pca_sklearn.fit_transform(X_scaled)

print("\n=== sklearn PCA for comparison ===")
print(f"explained variance ratio: {pca_sklearn.explained_variance_ratio_.round(4)}")
print(f"cumulative variance: {np.cumsum(pca_sklearn.explained_variance_ratio_).round(4)}")

# check they match (signs might flip, that's ok)
print(f"\nresults match (approx): {np.allclose(np.abs(X_pca_scratch), np.abs(X_pca_sklearn), atol=1e-10)}")

# ============================================
# 3. explained variance — how many components?
# ============================================

print("\n=== explained variance (all components) ===")
pca_full = PCAFromScratch()  # all components
pca_full.fit(X_scaled)

for i, (var, cumvar) in enumerate(zip(
    pca_full.explained_variance_ratio,
    np.cumsum(pca_full.explained_variance_ratio)
)):
    bar = '#' * int(var * 50)
    print(f"PC{i+1}: {var:.4f} ({cumvar:.4f} cumulative) {bar}")

print(f"\nwith 2 components we keep {np.cumsum(pca_full.explained_variance_ratio)[1]:.1%} of variance")
print(f"with 3 components we keep {np.cumsum(pca_full.explained_variance_ratio)[2]:.1%} of variance")

# ============================================
# 4. scree plot (text version — no matplotlib needed)
# ============================================

print("\n=== scree plot (text) ===")
print("variance explained by each component:")
for i, var in enumerate(pca_full.explained_variance_ratio):
    bar_len = int(var * 100)
    print(f"  PC{i+1}: {'█' * bar_len}{'░' * (100 - bar_len)} {var:.3f}")

# ============================================
# 5. reconstruction — how much info did we lose?
# ============================================

# reconstruct from 2 components
X_reconstructed = X_pca_scratch @ pca_scratch.components.T + pca_scratch.mean
reconstruction_error = np.mean((X_scaled - X_reconstructed) ** 2)
print(f"\nreconstruction MSE (2 components): {reconstruction_error:.6f}")

# with all components — zero error
X_full_recon = pca_full.transform(X_scaled) @ pca_full.components.T + pca_full.mean
print(f"reconstruction MSE (all components): {np.mean((X_scaled - X_full_recon)**2):.10f}")

# ============================================
# 6. practical usage: reduce + train classifier
# ============================================

from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

# original features
svc_original = SVC()
scores_original = cross_val_score(svc_original, X_scaled, y, cv=5)

# PCA features
svc_pca = SVC()
scores_pca = cross_val_score(svc_pca, X_pca_scratch, y, cv=5)

print(f"\n=== classification performance ===")
print(f"4 features: {scores_original.mean():.4f} +/- {scores_original.std():.4f}")
print(f"2 PCA features: {scores_pca.mean():.4f} +/- {scores_pca.std():.4f}")

# TODO: try PCA on a higher-dimensional dataset (e.g., digits 8x8=64 features)
# TODO: implement SVD-based PCA and compare with eigendecomposition
# TODO: add kernel PCA for non-linear dimensionality reduction
