import numpy as np

# reshaping is the bane of my existence but also super important

arr = np.arange(12)
print("original:", arr, "shape:", arr.shape)

# --- reshape ---
reshaped = arr.reshape(3, 4)
print("reshape (3,4):\n", reshaped)

reshaped2 = arr.reshape(4, 3)
print("reshape (4,3):\n", reshaped2)

# -1 means "figure it out for me"
auto = arr.reshape(2, -1)  # 2 rows, auto cols
print("auto reshape:", auto.shape)  # should be (2, 6)

# 3D reshape
cube = arr.reshape(2, 3, 2)
print("3D shape:", cube.shape)

# --- flatten vs ravel ---
mat = np.array([[1, 2, 3], [4, 5, 6]])

flat = mat.flatten()    # always returns a copy
rav = mat.ravel()       # returns a view if possible (faster)

print("flatten:", flat)
print("ravel:", rav)

# modifying ravel's view affects original
rav[0] = 999
print("after ravel modify, original:\n", mat)  # mat changes!

# flatten doesn't affect original
flat[0] = 888
print("after flatten modify, original:\n", mat)  # mat stays same

# --- transpose ---
m = np.array([[1, 2, 3], [4, 5, 6]])
print("transpose:\n", m.T)
print("shape before:", m.shape, "after:", m.T.shape)

# for higher dims — use swapaxes or np.transpose
t3d = np.ones((2, 3, 4))
print("3D transpose:", np.transpose(t3d, (1, 0, 2)).shape)  # swap axis 0 and 1

# --- expand_dims and squeeze ---
v = np.array([1, 2, 3])
print("before expand:", v.shape)
v2 = np.expand_dims(v, axis=1)
print("after expand (axis=1):", v2.shape)  # (3,1)

# squeeze removes size-1 dims
back = np.squeeze(v2)
print("after squeeze:", back.shape)  # back to (3,)

# TODO: np.newaxis is same as expand_dims — which is cleaner?
# also tile and repeat for repeating arrays
