# linear algebra for ML

linear algebra is the language of ML. these are the core concepts — vectors, matrices, eigenvalues, SVD. the SVD one connects directly to PCA which i use everywhere in ML.

## files

- `01_vectors_and_dot_product.py` — vector ops, dot product, cosine similarity, why it matters in ML
- `02_matrices_and_transformations.py` — matrix operations, rotation, scaling, transpose
- `03_eigenvalues_eigenvectors.py` — manual calculation, np.linalg.eig, geometric meaning
- `04_svd_decomposition.py` — SVD from scratch, np.linalg.svd, why it's used
- `05_why_svd_matters_in_ml.py` — PCA connection, image compression, truncated SVD

## running

```bash
cd ~/Desktop/ml-journey/06-linear-algebra
python 01_vectors_and_dot_product.py
```

## key takeaways

- dot product = similarity measure, core of every neural network layer
- matrices are transformations, eigenvectors are the "natural axes" of those transforms
- SVD decomposes ANY matrix into rotation + scaling + rotation
- PCA is just SVD on centered data — it finds directions of maximum variance
- truncated SVD lets you compress data by keeping only the important directions
