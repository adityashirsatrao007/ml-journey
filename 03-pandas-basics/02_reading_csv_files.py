import pandas as pd
import os

# --- creating a dummy csv first so we have something to read ---
sample_data = {
    "student": ["rohan", "priya", "amit", "neha", "vikram"],
    "math": [88, 92, 75, 60, 95],
    "science": [90, 85, 70, 65, 88],
    "english": [78, 95, 80, 72, 90],
}
df_temp = pd.DataFrame(sample_data)
csv_path = "sample_students.csv"
df_temp.to_csv(csv_path, index=False)
print("created sample csv:", csv_path)

# --- reading it back ---
df = pd.read_csv(csv_path)
print("\n--- head (first 3 rows) ---")
print(df.head(3))

print("\n--- dtypes ---")
print(df.dtypes)
# int64 for all score columns — makes sense

print("\n--- info ---")
df.info()
# shows non-null counts, memory usage etc

print("\n--- describe ---")
print(df.describe())
# gives count, mean, std, min, 25%, 50%, 75%, max for numeric cols

# --- other useful read_csv options ---

# if csv had no header row:
# df2 = pd.read_csv("file.csv", header=None)

# if specific columns:
# df3 = pd.read_csv("file.csv", usecols=["student", "math"])

# set a column as index while reading:
# df4 = pd.read_csv("file.csv", index_col="student")

# handle missing values on read:
# df5 = pd.read_csv("file.csv", na_values=["N/A", "-", ""])

# --- exploring ---

print("\n--- columns ---")
print(list(df.columns))

print("\n--- shape ---")
print(f"{df.shape[0]} rows, {df.shape[1]} columns")

print("\n--- index ---")
print(df.index)

# quick stats on a single column
print("\n--- math stats ---")
print(f"mean: {df['math'].mean():.1f}")
print(f"max: {df['math'].max()}")
print(f"min: {df['math'].min()}")

# cleanup
os.remove(csv_path)
print("\ncleaned up sample csv")

# TODO: try reading with different encodings — utf-8 vs latin-1 matters sometimes
# TODO: large files — use nrows param to read just first N rows for preview
