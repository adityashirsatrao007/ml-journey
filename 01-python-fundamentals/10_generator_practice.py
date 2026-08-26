# generators - yield, generator expressions, itertools basics

# generator function
def countdown(n):
    print("starting countdown")
    while n > 0:
        yield n
        n -= 1
    print("liftoff!")

# generators are lazy - nothing runs until you iterate
gen = countdown(5)
print(next(gen))  # 5
print(next(gen))  # 4
# rest runs in for loop
for val in gen:
    print(val, end=" ")
print()

# generator expression (like list comp but with parentheses)
squares = (x**2 for x in range(10))  # note: () not []
print(sum(squares))  # 0+1+4+9+...

# infinite generator
def fibonacci():
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b

# take first 10 fib numbers
fib = fibonacci()
first_10 = [next(fib) for _ in range(10)]
print(first_10)

# reading large files with generators
def read_large_file(path):
    with open(path, "r") as f:
        for line in f:
            yield line.strip()

# itertools basics
from itertools import count, cycle, islice, chain

# count from 10
counter = count(start=10, step=2)
print(list(islice(counter, 5)))  # [10, 12, 14, 16, 18]

# cycle through list
cycler = cycle(["A", "B", "C"])
print(list(islice(cycler, 7)))  # ['A','B','C','A','B','C','A']

# chain multiple iterables
list1 = [1, 2, 3]
list2 = [4, 5, 6]
combined = list(chain(list1, list2))
print(combined)

# TODO: practice groupby, product, permutations
# generators are key for ML data pipelines i think
# also need to understand send() and throw() for generators

print("\n--- done with generators ---")
