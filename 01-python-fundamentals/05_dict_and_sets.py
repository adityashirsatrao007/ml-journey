# dict and set operations - dicts, sets, Counter, defaultdict

# dict basics
person = {"name": "aditya", "age": 25, "lang": "python"}
print(person["name"])

# safe access
print(person.get("email", "no email found"))

# adding/updating
person["city"] = "solapur"
person["age"] = 26
print(person)

# iterate
for key, val in person.items():
    print(f"{key}: {val}")

# dict comprehension
squares = {x: x**2 for x in range(1, 6)}
print(squares)

# set basics
a = {1, 2, 3, 4}
b = {3, 4, 5, 6}

print(a & b)   # intersection {3, 4}
print(a | b)   # union {1, 2, 3, 4, 5, 6}
print(a - b)   # difference {1, 2}

# sets remove duplicates
nums = [1, 1, 2, 2, 3, 3]
print(set(nums))  # {1, 2, 3}

# Counter
from collections import Counter

words = ["apple", "banana", "apple", "cherry", "banana", "apple"]
counts = Counter(words)
print(counts)          # Counter({'apple': 3, 'banana': 2, 'cherry': 1})
print(counts.most_common(2))

# defaultdict
from collections import defaultdict

# grouping by first letter
grouped = defaultdict(list)
for w in ["apple", "avocado", "banana", "blueberry", "cherry"]:
    grouped[w[0]].append(w)

print(dict(grouped))

# TODO: practice OrderedDict, namedtuple
# also Counter has some cool methods i keep forgetting

print("\n--- done with dict and sets ---")
