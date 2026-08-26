import numpy as np
import time

# performance comparison — the whole reason numpy exists

SIZE = 5_000_000
a = np.random.rand(SIZE)
b = np.random.rand(SIZE)

print(f"array size: {SIZE:,}\n")

# --- addition ---
# python
start = time.time()
res_py = [a[i] + b[i] for i in range(SIZE)]
t_py = time.time() - start

# numpy
start = time.time()
res_np = a + b
t_np = time.time() - start

print(f"addition — python: {t_py:.3f}s | numpy: {t_np:.6f}s | speedup: {t_py/t_np:.0f}x")

# --- multiplication ---
start = time.time()
res_py = [a[i] * b[i] for i in range(SIZE)]
t_py = time.time() - start

start = time.time()
res_np = a * b
t_np = time.time() - start

print(f"multiply — python: {t_py:.3f}s | numpy: {t_np:.6f}s | speedup: {t_py/t_np:.0f}x")

# --- sum ---
start = time.time()
s_py = sum(a)
t_py = time.time() - start

start = time.time()
s_np = np.sum(a)
t_np = time.time() - start

print(f"sum — python: {t_py:.3f}s | numpy: {t_np:.6f}s | speedup: {t_py/t_np:.0f}x")

# --- dot product ---
start = time.time()
d_py = sum(a[i] * b[i] for i in range(SIZE))
t_py = time.time() - start

start = time.time()
d_np = np.dot(a, b)
t_np = time.time() - start

print(f"dot product — python: {t_py:.3f}s | numpy: {t_np:.6f}s | speedup: {t_py/t_np:.0f}x")

# --- cumulative sum ---
start = time.time()
cs_py = []
running = 0
for x in a:
    running += x
    cs_py.append(running)
t_py = time.time() - start

start = time.time()
cs_np = np.cumsum(a)
t_np = time.time() - start

print(f"cumsum — python: {t_py:.3f}s | numpy: {t_np:.6f}s | speedup: {t_py/t_np:.0f}x")

# --- matrix multiply (small but repeated) ---
M = np.random.rand(100, 100)
start = time.time()
for _ in range(1000):
    _ = M @ M
t_np = time.time() - start
print(f"\n1000 matmul (100x100): {t_np:.3f}s")

print("\nconclusion: numpy wins every time. vectorize everything.")
# TODO: try with bigger arrays and see if the gap widens
