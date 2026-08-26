import numpy as np

# SVD (Singular Value Decomposition) — the Swiss army knife of linear algebra
# any matrix can be decomposed into U * Sigma * V^T

# let's start with a simple matrix
A = np.array([[3, 1],
              [1, 3]])

print("matrix A:")
print(A)

# numpy SVD
U, sigma, Vt = np.linalg.svd(A)

print("\n--- numpy SVD ---")
print("U:\n", np.round(U, 4))
print("sigma (singular values):", np.round(sigma, 4))
print("Vt:\n", np.round(Vt, 4))

# reconstruct to verify
Sigma = np.diag(sigma)
reconstructed = U @ Sigma @ Vt
print("\nreconstruction U @ diag(sigma) @ Vt:")
print(np.round(reconstructed, 4))
print("matches original?", np.allclose(A, reconstructed))

# manual SVD for a 2x2 matrix
# this is tedious but good to understand
# step 1: compute A^T @ A
AtA = A.T @ A
print("\nA^T @ A:\n", AtA)

# step 2: eigenvalues of A^T @ A give us singular values squared
eigvals, eigvecs = np.linalg.eig(AtA)
# singular values are sqrt of eigenvalues (sorted desc)
sigma_manual = np.sqrt(np.sort(eigvals)[::-1])
print("singular values (manual):", np.round(sigma_manual, 4))

# step 3: V comes from eigenvectors of A^T @ A
V = eigvecs[:, np.argsort(eigvals)[::-1]]
print("V (manual):\n", np.round(V, 4))

# step 4: U = A @ V / sigma
U_manual = np.zeros_like(A, dtype=float)
for i in range(len(sigma_manual)):
    if sigma_manual[i] > 1e-10:  # avoid division by zero
        U_manual[:, i] = A @ V[:, i] / sigma_manual[i]
print("U (manual):\n", np.round(U_manual, 4))

# why does SVD matter?
# 1. dimensionality reduction — keep only top k singular values
# 2. noise removal — small singular values are often noise
# 3. PCA is literally SVD on centered data
# 4. recommender systems — matrix factorization for collaborative filtering

# the singular values tell you the "importance" of each direction
print("\n--- singular value importance ---")
total = np.sum(sigma)
for i, s in enumerate(sigma):
    print(f"SV {i}: {s:.4f} ({s/total*100:.1f}% of total)")

# TODO: try SVD on a rectangular matrix (more rows than cols)
# TODO: try SVD on a rank-deficient matrix — what happens to sigma?
# TODO: connect this to the eigenvector notebook
