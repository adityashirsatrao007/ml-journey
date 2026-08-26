import numpy as np

# --- basic array creation ---
a = np.array([1, 2, 3, 4, 5])
print("1D array:", a)
print("shape:", a.shape, "dtype:", a.dtype)

# 2D array
b = np.array([[1, 2, 3], [4, 5, 6]])
print("2D array:\n", b)
print("shape:", b.shape)

# --- zeros and ones ---
z = np.zeros((3, 4))
print("zeros:\n", z)

o = np.ones((2, 2, 3))
print("ones shape:", o.shape)

# TODO: try np.full() and np.empty() later

# --- arange and linspace ---
r1 = np.arange(0, 10, 2)  # start, stop, step
print("arange:", r1)

r2 = np.linspace(0, 1, 5)  # 5 evenly spaced points from 0 to 1
print("linspace:", r2)

# --- random stuff ---
rand_arr = np.random.rand(3, 3)
print("random 3x3:\n", rand_arr)

randn_arr = np.random.randn(4)
print("standard normal:", randn_arr)

# TODO: explore np.random.randint and np.random.seed in file 07

# quick sanity check — does arange vs linspace differ?
print("arange type:", type(r1))
print("linspace type:", type(r2))
