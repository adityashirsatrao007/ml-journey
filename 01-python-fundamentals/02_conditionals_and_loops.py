# conditionals and loops - if/elif/else, for, while, break/continue

# if elif else
score = 85

if score >= 90:
    print("grade A")
elif score >= 80:
    print("grade B")
elif score >= 70:
    print("grade C")
else:
    print("idk man thats bad")

# nested if (not the cleanest but whatever)
temp = 32
if temp > 30:
    print("hot")
    if temp > 40:
        print("bruh its burning outside")

# for loop
fruits = ["apple", "banana", "mango"]
for f in fruits:
    print(f)

# range
for i in range(5):
    print(i, end=" ")
print()  # newline

# enumerate is nice
for idx, val in enumerate(fruits):
    print(f"{idx}: {val}")

# while loop
count = 0
while count < 5:
    print(count, end=" ")
    count += 1
print()

# break and continue
for num in range(10):
    if num == 3:
        continue  # skip 3
    if num == 7:
        break     # stop at 7
    print(num, end=" ")
print()

# TODO: practice more with while True loops for user input
# also need to understand for-else and while-else

# nested loops
matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
for row in matrix:
    for val in row:
        print(val, end=" ")
    print()

print("\n--- done with conditionals and loops ---")
