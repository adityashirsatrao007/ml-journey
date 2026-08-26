import pandas as pd
import numpy as np

# --- create data with missing values ---
data = {
    "name": ["rohan", "priya", "amit", "neha", "vikram", None],
    "age": [22, np.nan, 23, 21, 28, 25],
    "salary": [45000, 55000, np.nan, 42000, 62000, 51000],
    "rating": [4.5, 3.8, 4.2, np.nan, np.nan, 4.0],
}
df = pd.DataFrame(data)
print("original (messy) data:")
print(df)

# --- detecting missing values ---

print("\n--- isnull ---")
print(df.isnull())
# returns boolean df

print("\n--- null count per column ---")
print(df.isnull().sum())

# percentage of missing
print("\n--- null percentage ---")
print((df.isnull().sum() / len(df) * 100).round(1))

# --- dropping ---

# drop rows with ANY null
print("\n--- drop rows with any null ---")
print(df.dropna())

# drop rows where all values are null (none here, but useful)
# print(df.dropna(how="all"))

# drop cols with any null
print("\n--- drop cols with null ---")
print(df.dropna(axis=1))

# drop rows where specific col is null
print("\n--- drop rows where name is null ---")
print(df.dropna(subset=["name"]))

# threshold — drop row if less than N non-null values
# print(df.dropna(thresh=3))

# --- filling ---

# fill with a single value
print("\n--- fill all nulls with 0 ---")
print(df.fillna(0))

# fill with column-specific values
fill_vals = {"name": "unknown", "age": df["age"].mean(), "salary": 0, "rating": 0}
print("\n--- fill with specific values ---")
print(df.fillna(fill_vals))

# forward fill (use last valid value)
print("\n--- ffill ---")
print(df.ffill())

# backward fill (use next valid value)
print("\n--- bfill ---")
print(df.bfill())

# fill with mean (common pattern)
df["age_filled"] = df["age"].fillna(df["age"].mean())
print("\n--- age with mean fill ---")
print(df[["age", "age_filled"]])

# --- interpolate ---

# linear interpolation — good for time series data
df["rating_interp"] = df["rating"].interpolate()
print("\n--- rating interpolated ---")
print(df[["rating", "rating_interp"]])

# replace specific values
df2 = df.copy()
df2["name"] = df2["name"].replace({None: "missing_person"})
print("\n--- using replace ---")
print(df2[["name"]])

# TODO: for real datasets, figure out WHY data is missing — random vs systematic
# TODO: sometimes filling with group mean is better than global mean
