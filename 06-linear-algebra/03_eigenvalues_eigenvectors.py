import numpy as np

# eigenvalues and eigenvectors — the "special directions" of a matrix

# what are they?
# for a matrix A, eigenvectors are directions that don't change when A is applied
# eigenvalues tell you how much they get stretched
# A @ v = lambda * v  where v is eigenvector, lambda is eigenvalue

A = np.array([[4, 2],
              [1, 3]])

print("matrix A:")
print(A)

# numpy's eigenvalue decomposition
eigenvalues, eigenvectors = np.linalg.eig(A)

print("\neigenvalues:", eigenvalues)
print("eigenvectors (columns):")
print(eigenvectors)

# let's verify: A @ v should equal lambda * v
for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    lam = eigenvalues[i]
    lhs = A @ v
    rhs = lam * v
    print(f"\neigenvector {i}: {np.round(v, 4)}")
    print(f"eigenvalue {i}: {lam:.4f}")
    print(f"A @ v = {np.round(lhs, 4)}")
    print(f"lambda * v = {np.round(rhs, 4)}")
    print(f"match: {np.allclose(lhs, rhs)}")

# manual calculation for 2x2 matrix
# det(A - lambda*I) = 0 gives us the characteristic polynomial
# for [[4,2],[1,3]]:
# (4-lambda)(3-lambda) - 2 = 0
# lambda^2 - 7*lambda + 10 = 0
# (lambda-5)(lambda-2) = 0
# so eigenvalues are 5 and 2

print("\n--- manual eigenvalue calc ---")
trace = A[0,0] + A[1,1]  # sum of eigenvalues = trace
det = A[0,0]*A[1,1] - A[0,1]*A[1,0]  # product of eigenvalues = det
print(f"trace = {trace}, det = {det}")
print(f"eigenvalues from quadratic: lambda^2 - {trace}*lambda + {det} = 0")

# geometric interpretation
# eigenvectors point along the "natural axes" of the transformation
# scaling happens only along these directions
# in PCA, the eigenvectors of the covariance matrix = principal components
# the eigenvalues tell us how much variance each direction captures

print("\n--- geometric meaning ---")
print("eigenvector 0 points along:", np.round(eigenvectors[:, 0], 4))
print("this direction gets scaled by:", eigenvalues[0])
print("eigenvector 1 points along:", np.round(eigenvectors[:, 1], 4))
print("this direction gets scaled by:", eigenvalues[1])

# TODO: try with a symmetric matrix — eigenvectors should be orthogonal
# TODO: try with a singular matrix — one eigenvalue should be 0
# TODO: visualize eigenvectors on a plot with the transformation
