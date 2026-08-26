# practicing variables and types - int, float, str, bool
# type casting, f-strings, basic stuff

x = 10
y = 3.14
name = "aditya"
is_cool = True

print(type(x))   # <class 'int'>
print(type(y))   # <class 'float'>
print(type(name))

# type casting
z = "42"
z_num = int(z)
z_float = float(z)
print(z_num + 1)  # should be 43

# float precision is weird sometimes
a = 0.1 + 0.2
print(a)          # 0.30000000000000004 ???
print(a == 0.3)   # False lol

# f-strings are goated
age = 25
print(f"i am {age} years old")
print(f"next year i'll be {age + 1}")

# multiple assignments
p, q, r = 1, 2, 3
print(p, q, r)

# swapping
p, q = q, p
print(f"after swap: {p}, {q}")

# string stuff
s = "hello world"
print(s.upper())
print(s.split(" "))
print(s.replace("world", "there"))

# TODO: try some string slicing next time
# also what's the deal with unicode strings?

# bool stuff
print(bool(0))     # False
print(bool(""))    # False
print(bool("hi"))  # True

# this is useful for checking if list is empty
my_list = []
if not my_list:
    print("list is empty bro")

print("\n--- done with variables ---")
