import numpy as np

# matrices and transformations — how ML manipulates data

# creating matrices
M = np.array([[1, 2],
              [3, 4]])

print("matrix M:")
print(M)
print("shape:", M.shape)

# basic operations
print("\n--- basic matrix ops ---")
print("M + M:\n", M + M)
print("M * 2:\n", M * 2)
print("M @ M (matrix multiply):\n", M @ M)  # same as np.dot(M, M) for 2D

# transpose — swaps rows and cols
# super common in ML for matching dimensions
print("\ntranspose of M:")
print(M.T)

# identity matrix — the "do nothing" matrix
I = np.eye(3)
print("\n3x3 identity:\n", I)
print("M @ I == M:", np.allclose(M @ np.eye(2), M))  # True, multiplying by identity changes nothing

# determinant — tells us if matrix is invertible and volume scaling factor
det = np.linalg.det(M)
print("\ndet(M):", det)
print("det != 0 so M is invertible:", det != 0)

# inverse — undo a transformation
M_inv = np.linalg.inv(M)
print("\nM @ M_inv (should be identity):\n", np.round(M @ M_inv, 10))

# --- transformations ---

# rotation matrix (2D)
# rotates a vector by theta degrees
theta = np.pi / 4  # 45 degrees
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
print("\nrotation matrix (45 deg):\n", np.round(R, 3))

v = np.array([1, 0])  # point on x-axis
v_rotated = R @ v
print("v [1,0] rotated 45 deg:", np.round(v_rotated, 3))
# should be roughly [0.707, 0.707]

# scaling matrix
S = np.array([[2, 0],
              [0, 0.5]])  # stretch x, squash y
v_scaled = S @ v
print("\nscaling matrix [2, 0.5]:")
print("v [1,0] scaled:", v_scaled)  # [2, 0]

# combining transforms — order matters!
# first rotate, then scale: S @ R @ v
combined = S @ R @ v
print("\nrotate then scale:", np.round(combined, 3))

# TODO: visualize these transformations with matplotlib arrows
# TODO: check what happens with non-square matrices (projections?)

# in ML, weight matrices ARE transformation matrices
# they transform input data into a different representation
# that's literally what a linear layer in a neural net does
