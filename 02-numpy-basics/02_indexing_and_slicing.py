import numpy as np

# --- 1D indexing ---
arr = np.array([10, 20, 30, 40, 50])
print("first:", arr[0])
print("last:", arr[-1])
print("slice [1:4]:", arr[1:4])

# --- 2D indexing ---
mat = np.array([[1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]])

print("mat[0][1]:", mat[0, 1])  # row 0, col 1
print("mat[1, :]:", mat[1, :])  # entire row 1
print("mat[:, 2]:", mat[:, 2])  # entire col 2

# --- boolean indexing ---
data = np.array([1, 5, 3, 8, 2, 9, 4])
mask = data > 4
print("mask:", mask)
print("filtered:", data[mask])  # should give [5, 8, 9]

# another way — directly
print("direct filter:", data[data > 4])

# --- fancy indexing ---
indices = [0, 2, 4]
print("fancy select:", arr[indices])  # picks elements at 0, 2, 4

# 2D fancy indexing
rows = np.array([0, 2])
cols = np.array([1, 2])
print("2D fancy:", mat[rows, cols])  # mat[0,1] and mat[2,2]

# TODO: try negative indices in fancy indexing
# does boolean indexing return a copy or view? need to check

# debug
print("original data after filtering:", data)  # should still be unchanged
