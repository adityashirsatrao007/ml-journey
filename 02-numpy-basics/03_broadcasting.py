import numpy as np

# broadcasting is weird at first but super useful
# rule: dimensions are compatible if they're equal OR one of them is 1

a = np.array([1, 2, 3])       # shape (3,)
b = np.array([[1], [2], [3]])  # shape (3, 1)

# this works — (3,) + (3,1) -> broadcasts to (3,3)
result = a + b
print("a + b:\n", result)
print("shape:", result.shape)

# scalar broadcasting
arr = np.array([1, 2, 3, 4])
print("arr + 10:", arr + 10)  # adds 10 to every element

# what about mismatched dims?
x = np.ones((3, 4))
y = np.ones((2, 4))
try:
    print(x + y)
except ValueError as e:
    print("this fails:", e)
    # 3 != 2 and neither is 1, so can't broadcast

# broadcasting in action — normalize a column
data = np.array([[1, 200],
                 [2, 300],
                 [3, 400]])
print("original:\n", data)

# subtract mean of each column
col_means = data.mean(axis=0)
print("col means:", col_means)
normalized = data - col_means
print("normalized:\n", normalized)

# TODO: remember — broadcasting happens from RIGHT to LEFT
# (3,4) + (4,) works
# (3,4) + (3,) does NOT work

# another test
m1 = np.ones((2, 3, 4))
m2 = np.ones((3, 4))
print("3D + 2D:", (m1 + m2).shape)  # should be (2, 3, 4)
