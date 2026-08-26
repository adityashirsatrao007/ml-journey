import numpy as np

# vectors and dot product — the bread and butter of ML

# creating vectors
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print("vector a:", a)
print("vector b:", b)

# basic operations
print("\n--- basic vector ops ---")
print("a + b:", a + b)
print("a * 2 (scalar multiply):", a * 2)
print("a dot b:", np.dot(a, b))  # 1*4 + 2*5 + 3*6 = 32

# dot product from scratch
def my_dot(x, y):
    """dot product without numpy shortcut"""
    if len(x) != len(y):
        raise ValueError("vectors must be same length lol")
    result = 0
    for i in range(len(x)):
        result += x[i] * y[i]
    return result

print("\nmy_dot(a, b):", my_dot(a, b))

# cosine similarity — dot product normalized
# this is HUGE in ML. similarity between vectors = how aligned they are
def cosine_sim(x, y):
    """cosine similarity between two vectors"""
    dot = np.dot(x, y)
    norm_x = np.sqrt(np.dot(x, x))
    norm_y = np.sqrt(np.dot(y, y))
    return dot / (norm_x * norm_y)

print("\n--- cosine similarity ---")
print("cosine_sim(a, b):", cosine_sim(a, b))  # close to 1 means similar direction

# why does this matter in ML?
# think about text embeddings — each document is a vector in high-D space
# if two docs have similar meaning, their vectors point in similar direction
# so cosine similarity tells us how semantically close they are

c = np.array([1, 0, 0])
d = np.array([0, 1, 0])
print("cosine_sim([1,0,0], [0,1,0]):", cosine_sim(c, d))  # 0 = orthogonal = unrelated

# dot product is also the core of neural networks
# y = w1*x1 + w2*x2 + ... + bias  <-- this IS a dot product + bias
weights = np.array([0.5, 0.3, 0.2])
inputs = np.array([1.0, 0.0, 1.0])
output = np.dot(weights, inputs) + 0.1  # bias
print("\nneuron output (dot product + bias):", output)

# TODO: try this with actual word embeddings from gensim or something
# TODO: visualize vectors in 2D to see cosine similarity visually
