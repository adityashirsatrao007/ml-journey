# list comprehensions - basic to nested, conditions

# basic
nums = [1, 2, 3, 4, 5]
squares = [x**2 for x in nums]
print(squares)

# with condition
evens = [x for x in nums if x % 2 == 0]
print(evens)

# if else in comprehension
labels = ["even" if x % 2 == 0 else "odd" for x in nums]
print(labels)

# nested loops
pairs = [(x, y) for x in range(3) for y in range(3)]
print(pairs)

# flattening a matrix
matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
flat = [val for row in matrix for val in row]
print(flat)

# string comprehension
words = ["hello", "world"]
upper_words = [w.upper() for w in words]
print(upper_words)

# dict comprehension
word_len = {w: len(w) for w in words}
print(word_len)

# set comprehension - removes duplicates
nums2 = [1, 1, 2, 2, 3, 3]
unique_squares = {x**2 for x in nums2}
print(unique_squares)

# nested comprehension
transpose = [[row[i] for row in matrix] for i in range(3)]
print(transpose)

# TODO: this gets unreadable fast, need to find balance
# also practice with more complex conditions

print("\n--- done with list comprehensions ---")
