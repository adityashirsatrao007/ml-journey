import numpy as np

A = np.array([[4, 2],
              [1, 3]])

# --- determinant ---
det = np.linalg.det(A)
print("det(A):", det)
print("det is", "non-zero" if abs(det) > 1e-10 else "singular")

# --- inverse ---
if abs(det) > 1e-10:
    A_inv = np.linalg.inv(A)
    print("inverse:\n", A_inv)
    print("A @ A_inv ≈ I?", np.allclose(A @ A_inv, np.eye(2)))

# --- eigenvalues and eigenvectors ---
eigenvalues, eigenvectors = np.linalg.eig(A)
print("eigenvalues:", eigenvalues)
print("eigenvectors:\n", eigenvectors)

# verify: A @ v = lambda * v
for i in range(len(eigenvalues)):
    lhs = A @ eigenvectors[:, i]
    rhs = eigenvalues[i] * eigenvectors[:, i]
    print(f"eigen check {i}:", np.allclose(lhs, rhs))

# --- SVD ---
U, S, VT = np.linalg.svd(A)
print("\nSVD:")
print("U:\n", U)
print("S:", S)
print("VT:\n", VT)

# reconstruct
reconstructed = U @ np.diag(S) @ VT
print("reconstructed ≈ A?", np.allclose(reconstructed, A))

# --- solving linear systems ---
# Ax = b
b = np.array([8, 5])
x = np.linalg.solve(A, b)
print("\nsolution x:", x)
print("A @ x =", A @ x)  # should equal b

# TODO: explore np.linalg.lstsq for overdetermined systems
# also QR decomposition — np.linalg.qr
