# functions and lambda - def, *args, **kwargs, lambda, map, filter

# basic function
def greet(name):
    print(f"hey {name}!")

greet("aditya")

# with return
def add(a, b):
    return a + b

print(add(3, 5))

# default args
def power(base, exp=2):
    return base ** exp

print(power(3))    # 9
print(power(3, 3)) # 27

# *args and **kwargs
def show_args(*args, **kwargs):
    print("args:", args)
    print("kwargs:", kwargs)

show_args(1, 2, 3, name="aditya", lang="python")

# lambda - one liner functions
square = lambda x: x * x
print(square(5))

# map - apply function to list
nums = [1, 2, 3, 4, 5]
squared = list(map(lambda x: x**2, nums))
print(squared)

# filter
evens = list(filter(lambda x: x % 2 == 0, nums))
print(evens)

# list comprehension is usually better than map/filter
squared2 = [x**2 for x in nums]
print(squared2)

# TODO: write a function that takes a list and returns only unique items
# also need to practice nested functions and closures

# function as argument
def apply_twice(func, val):
    return func(func(val))

print(apply_twice(lambda x: x + 3, 7))  # 13

print("\n--- done with functions and lambda ---")
