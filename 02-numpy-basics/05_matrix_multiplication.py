import numpy as np

# --- basic dot product ---
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# dot product = sum of element-wise multiply
print("dot product:", np.dot(a, b))  # 1*4 + 2*5 + 3*6 = 32

# --- matrix multiplication ---
A = np.array([[1, 2],
              [3, 4]])

B = np.array([[5, 6],
              [7, 8]])

# these all do the same thing
C1 = np.dot(A, B)
C2 = A @ B
C3 = np.matmul(A, B)

print("A @ B:\n", C2)
print("all same?", np.array_equal(C1, C2) and np.array_equal(C2, C3))

# --- shape matching ---
# (2,3) @ (3,2) -> (2,2)
X = np.ones((2, 3))
Y = np.ones((3, 2))
print("(2,3) @ (3,2) shape:", (X @ Y).shape)

# this should fail — (2,3) @ (2,3) won't work
try:
    print(X @ Y.T)  # transpose makes it work
except ValueError as e:
    print("shapes don't match:", e)

# broadcasting doesn't apply here — matmul is strict about shapes
# only the last two dims matter for 2D arrays

# --- vector @ matrix ---
v = np.array([1, 2, 3])
M = np.array([[1, 0, 0],
              [0, 1, 0],
              [0, 0, 1]])
print("v @ I:", v @ M)  # should be same as v

# TODO: what happens with batched matmul? (3D arrays)
# also np.linalg.solve for solving Ax = b
