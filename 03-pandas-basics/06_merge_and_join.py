import pandas as pd

# --- two dataframes to merge ---

employees = pd.DataFrame({
    "emp_id": [1, 2, 3, 4],
    "name": ["rohan", "priya", "amit", "neha"],
    "dept_id": [101, 102, 101, 103],
})

departments = pd.DataFrame({
    "dept_id": [101, 102, 104],
    "dept_name": ["engineering", "hr", "marketing"],
})

print("employees:")
print(employees)
print("\ndepartments:")
print(departments)

# --- inner merge (only matching rows) ---
print("\n--- inner merge ---")
inner = pd.merge(employees, departments, on="dept_id", how="inner")
print(inner)
# neha(103) and marketing(104) dropped — no match

# --- left merge (keep all from left) ---
print("\n--- left merge ---")
left = pd.merge(employees, departments, on="dept_id", how="left")
print(left)
# neha kept with NaN dept_name

# --- right merge ---
print("\n--- right merge ---")
right = pd.merge(employees, departments, on="dept_id", how="right")
print(right)
# marketing kept with NaN employee info

# --- outer merge (all rows) ---
print("\n--- outer merge ---")
outer = pd.merge(employees, departments, on="dept_id", how="outer")
print(outer)

# --- merge on different column names ---
left_df = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
right_df = pd.DataFrame({"key": [1, 2, 4], "score": [10, 20, 30]})

print("\n--- merge on different keys ---")
print(pd.merge(left_df, right_df, left_on="id", right_on="key", how="inner"))

# --- concat (stacking) ---
df1 = pd.DataFrame({"col": [1, 2, 3]})
df2 = pd.DataFrame({"col": [4, 5, 6]})

print("\n--- concat vertical (default) ---")
print(pd.concat([df1, df2], ignore_index=True))

print("\n--- concat horizontal ---")
print(pd.concat([df1, df2], axis=1))

# --- index-based join ---
left_idx = pd.DataFrame({"A": [1, 2]}, index=["x", "y"])
right_idx = pd.DataFrame({"B": [3, 4]}, index=["x", "z"])

print("\n--- index join (like SQL full join on index) ---")
print(left_idx.join(right_idx, how="outer"))

# --- practice: adding salary info then merging ---
salaries = pd.DataFrame({
    "emp_id": [1, 2, 3, 4],
    "salary": [85000, 92000, 78000, 65000],
})

result = pd.merge(employees, salaries, on="emp_id")
print("\n--- merged with salary ---")
print(result)

# TODO: for big merges, check for duplicate keys — pd.merge has validate param
# TODO: suffixes param to handle overlapping column names
