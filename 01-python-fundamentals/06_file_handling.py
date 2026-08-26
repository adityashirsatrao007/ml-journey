# file handling - read/write, context managers, csv

import csv

# writing a file
with open("test_output.txt", "w") as f:
    f.write("line 1\n")
    f.write("line 2\n")
    f.write("line 3\n")

# reading a file
with open("test_output.txt", "r") as f:
    content = f.read()
    print(content)

# reading line by line
with open("test_output.txt", "r") as f:
    for line in f:
        print(line.strip())  # strip removes newline

# appending
with open("test_output.txt", "a") as f:
    f.write("line 4 (appended)\n")

# csv stuff
data = [
    ["name", "age", "city"],
    ["aditya", 25, "solapur"],
    ["rahul", 23, "pune"],
    ["priya", 26, "mumbai"]
]

with open("people.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(data)

# reading csv
with open("people.csv", "r") as f:
    reader = csv.reader(f)
    for row in reader:
        print(row)

# dict reader is nicer
with open("people.csv", "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        print(f"{row['name']} is {row['age']} from {row['city']}")

# cleanup
import os
os.remove("test_output.txt")
os.remove("people.csv")

# TODO: practice with json files too
# also need to handle file not found errors

print("\n--- done with file handling ---")
