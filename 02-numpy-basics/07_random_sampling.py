import numpy as np

# --- setting seed for reproducibility ---
np.random.seed(42)
print("seeded random:", np.random.rand(3))

# same seed = same output every time
np.random.seed(42)
print("same output?:", np.array_equal(np.random.rand(3), np.random.rand(3)))

# --- rand, randn, randint ---
print("\nuniform [0,1):", np.random.rand(2, 3))
print("standard normal:", np.random.randn(2, 3))
print("random int 0-9:", np.random.randint(0, 10, size=(3, 4)))

# --- choice ---
population = np.array([10, 20, 30, 40, 50])
sample = np.random.choice(population, size=3, replace=False)
print("sample without replacement:", sample)

# with replacement
sample_r = np.random.choice(population, size=5, replace=True)
print("sample with replacement:", sample_r)

# probabilities
probs = [0.1, 0.2, 0.3, 0.25, 0.15]
weighted = np.random.choice(population, size=10, p=probs)
print("weighted sample:", weighted)

# --- shuffle ---
arr = np.array([1, 2, 3, 4, 5])
np.random.shuffle(arr)  # in-place!
print("shuffled:", arr)

# permutation returns a new array
perm = np.random.permutation([1, 2, 3, 4, 5])
print("permutation:", perm)

# --- normal distribution stuff ---
data = np.random.normal(loc=5, scale=2, size=1000)
print(f"\nnormal dist: mean={data.mean():.2f}, std={data.std():.2f}")

# TODO: np.random.Generator (new API) vs legacy np.random
# the new way is np.random.default_rng()
rng = np.random.default_rng(seed=42)
print("new API:", rng.random((2, 2)))
