import numpy as np
import time

# element-wise operations — this is why numpy exists

a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])

print("add:", a + b)
print("multiply:", a * b)
print("power:", a ** 2)
print("sqrt:", np.sqrt(a))

# --- python loop vs numpy vectorization ---
# this is the big perf win

size = 10_000_000
arr1 = np.random.rand(size)
arr2 = np.random.rand(size)

# python loop way
start = time.time()
result_python = []
for i in range(size):
    result_python.append(arr1[i] + arr2[i])
python_time = time.time() - start
print(f"python loop: {python_time:.4f}s")

# numpy way
start = time.time()
result_np = arr1 + arr2
numpy_time = time.time() - start
print(f"numpy vectorized: {numpy_time:.6f}s")

print(f"speedup: {python_time / numpy_time:.1f}x faster with numpy")

# --- other vectorized ops ---
print("\nsum:", np.sum(a))
print("cumsum:", np.cumsum(a))
print("mean:", np.mean(a))
print("std:", np.std(a))

# TODO: add vs multiply axis
print("2D sum:\n", np.sum(np.ones((3, 4)), axis=0))
print("2D sum axis=1:", np.sum(np.ones((3, 4)), axis=1))

# note: np.add, np.multiply etc also work but + and * are cleaner
