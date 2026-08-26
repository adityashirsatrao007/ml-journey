import numpy as np

# boolean masking is basically filtering on steroids

data = np.array([15, 22, 8, 42, 33, 5, 19, 27])

# simple filter — give me everything > 20
mask = data > 20
print("mask:", mask)
print("filtered:", data[mask])

# --- np.where ---
# like a ternary operator for arrays
result = np.where(data > 20, data, 0)
print("where (clamp low):", result)  # replaces values <= 20 with 0

# nested conditions
grades = np.array([85, 42, 91, 67, 73, 55, 88])
letter = np.where(grades >= 90, 'A',
         np.where(grades >= 80, 'B',
         np.where(grades >= 70, 'C',
         np.where(grades >= 60, 'D', 'F'))))
print("grades:", letter)

# --- np.any and np.all ---
arr = np.array([True, True, False, True])
print("\nany true?:", np.any(arr))
print("all true?:", np.all(arr))

# practical use: check if any value is negative
signals = np.array([1.2, -0.5, 0.8, 3.1])
print("has negatives?:", np.any(signals < 0))

# check if all values in range
temps = np.array([22.1, 23.5, 21.8, 24.0])
print("all 20-25?:", np.all((temps >= 20) & (temps <= 25)))

# combining masks — use & | ~ not and or
mask1 = data > 10
mask2 = data < 30
combined = data[mask1 & mask2]
print("\n10 < x < 30:", combined)

# logical not
print("NOT > 20:", data[~mask])

# TODO: fancy indexing vs boolean mask — which is faster?
# also np.nonzero() returns indices where condition is true
indices = np.where(data > 20)[0]
print("indices > 20:", indices)
