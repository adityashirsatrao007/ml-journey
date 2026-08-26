import pandas as pd

# --- Series basics ---

# from a plain list
scores = pd.Series([88, 92, 75, 60])
print("scores:", scores)
print("score at index 2:", scores[2])

# with custom index
temperatures = pd.Series([32.1, 33.5, 30.0], index=["mon", "tue", "wed"])
print("\ntemps:", temperatures)
print("tuesday:", temperatures["tue"])

# from a dict — keys become index automatically
heights = pd.Series({"alice": 165, "bob": 180, "charlie": 172})
print("\nheights:\n", heights)

# --- DataFrame from dict of lists ---

data = {
    "name": ["rohan", "priya", "amit", "neha"],
    "age": [22, 25, 23, 21],
    "city": ["pune", "mumbai", "pune", "delhi"]
}
df = pd.DataFrame(data)
print("\n--- dataframe from dict ---")
print(df)

# --- DataFrame from list of dicts ---

rows = [
    {"product": "laptop", "price": 55000, "qty": 3},
    {"product": "mouse", "price": 450, "qty": 50},
    {"product": "keyboard", "price": 1200, "qty": 20},
]
df2 = pd.DataFrame(rows)
print("\n--- from list of dicts ---")
print(df2)

# --- useful stuff ---

# add a column on the fly
df2["total"] = df2["price"] * df2["qty"]
print("\nwith total column:")
print(df2)

# shape and columns
print("\nshape:", df.shape)
print("columns:", list(df.columns))

# random practice — what happens if i mix types?
# df["weird"] = [1, "two", 3.0, True]  # uncomment to test, pandas allows it but dont do this

print("\n--- series from single column ---")
names = df["name"]
print(type(names))  # its a Series
print(names.values)

# TODO: practice creating df from csv vs dict — csv is more common in real work
# TODO: try pd.DataFrame.from_records() sometime
