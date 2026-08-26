import numpy as np

# why SVD matters in ML — PCA, compression, and dimensionality reduction

# === PART 1: SVD and PCA ===
# PCA is literally just SVD on centered data
# step 1: center the data (subtract mean)
# step 2: compute SVD
# step 3: the right singular vectors (V) are the principal components

np.random.seed(42)
# create some correlated 2D data
n = 100
X = np.random.randn(n, 2) @ np.array([[2, 1], [1, 2]])

print("original data shape:", X.shape)
print("mean:", np.mean(X, axis=0))

# center the data
X_centered = X - np.mean(X, axis=0)

# SVD on centered data
U, sigma, Vt = np.linalg.svd(X_centered, full_matrices=False)

print("\n--- SVD results ---")
print("U shape:", U.shape)
print("sigma:", np.round(sigma, 2))
print("Vt:\n", np.round(Vt, 4))

# Vt rows are the principal components (directions of max variance)
# sigma tells us how much variance each component captures
variance_explained = sigma**2 / np.sum(sigma**2)
print("\nvariance explained by each PC:", np.round(variance_explained, 4))

# project data onto first principal component (dimensionality reduction!)
X_reduced = U[:, 0:1] * sigma[0]
print("\nreduced data shape:", X_reduced.shape)

# === PART 2: image compression with SVD ===
# images are just matrices! we can compress them with truncated SVD

# create a simple 8x8 "image" (grayscale)
image = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 1, 0, 1, 1, 0, 1, 0],
    [0, 1, 0, 1, 1, 0, 1, 0],
    [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
], dtype=float)

print("\n--- image compression with SVD ---")
print("original image (8x8):")
print(image.astype(int))

U_img, s_img, Vt_img = np.linalg.svd(image, full_matrices=False)
print("\nsingular values:", np.round(s_img, 2))

# try different ranks
for rank in [1, 2, 4, 8]:
    compressed = U_img[:, :rank] @ np.diag(s_img[:rank]) @ Vt_img[:rank, :]
    error = np.linalg.norm(image - compressed)
    # total info = 8*8 = 64 values, compressed = rank*(8+8+1) values
    saved = 64 - rank * (8 + 8 + 1)
    print(f"\nrank {rank}: error={error:.4f}, saved {saved} values ({saved/64*100:.0f}%)")
    print(compressed.round(2))

# === PART 3: truncated SVD for feature reduction ===
# in real ML, we use this on high-D data to reduce features
# sklearn has TruncatedSVD which does exactly this

# simulate a dataset with 10 features but only 3 matter
np.random.seed(0)
n_samples = 50
X_fake = np.random.randn(n_samples, 10)
# add structure to first 3 features
X_fake[:, :3] = X_fake[:, :3] @ np.diag([5, 3, 1])

U_f, s_f, Vt_f = np.linalg.svd(X_fake, full_matrices=False)
var_explained = s_f**2 / np.sum(s_f**2)

print("\n--- feature reduction ---")
print("singular values:", np.round(s_f, 2))
print("cumulative variance explained:")
cumvar = np.cumsum(var_explained)
for k in range(1, 6):
    print(f"  top {k} components: {cumvar[k-1]*100:.1f}%")

# keeping just 3 components captures most of the variance!
# that's the whole point of dimensionality reduction

# TODO: apply this to an actual dataset (iris, mnist, whatever)
# TODO: compare SVD-based PCA with sklearn's PCA implementation
# TODO: try image compression on a real image with PIL
