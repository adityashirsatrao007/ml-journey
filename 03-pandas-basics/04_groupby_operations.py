import pandas as pd

# --- setup ---
data = {
    "department": ["eng", "eng", "hr", "hr", "sales", "sales", "eng", "hr"],
    "employee": ["rohan", "priya", "amit", "neha", "vikram", "sonal", "karan", "meera"],
    "salary": [85000, 92000, 65000, 70000, 55000, 58000, 78000, 68000],
    "experience": [3, 5, 2, 4, 1, 3, 4, 2],
}
df = pd.DataFrame(data)
print("dataframe:")
print(df)

# --- basic groupby ---

# groupby department, get mean salary
print("\n--- avg salary by dept ---")
print(df.groupby("department")["salary"].mean())

# multiple aggregations
print("\n--- salary stats by dept ---")
print(df.groupby("department")["salary"].agg(["mean", "min", "max", "count"]))

# --- agg with dict (different agg per column) ---

print("\n--- agg dict approach ---")
print(df.groupby("department").agg({
    "salary": ["mean", "max"],
    "experience": "mean"
}))

# custom function in agg
print("\n--- salary range by dept ---")
print(df.groupby("department")["salary"].agg(lambda x: x.max() - x.min()))

# --- transform ---

# adds a new column with group mean (broadcasts back to original df shape)
df["dept_avg_salary"] = df.groupby("department")["salary"].transform("mean")
print("\n--- with transform (dept avg as new col) ---")
print(df[["department", "employee", "salary", "dept_avg_salary"]])

# deviation from group mean
df["salary_deviation"] = df["salary"] - df["dept_avg_salary"]
print("\n--- deviation from dept avg ---")
print(df[["employee", "salary", "dept_avg_salary", "salary_deviation"]])

# --- groupby with multiple keys ---

# this data doesnt have it but imagine grouping by dept + city or something
# df.groupby(["department", "city"])["salary"].mean()

# --- pivot_table (basically fancy groupby) ---

print("\n--- pivot table ---")
# imagine we had a 'quarter' column
# pd.pivot_table(df, values="salary", index="department", columns="quarter", aggfunc="mean")

# simpler version with what we have
pivot = df.pivot_table(values="salary", index="department", aggfunc=["mean", "sum"])
print(pivot)

# --- applying multiple functions to whole group ---
print("\n--- full groupby describe ---")
print(df.groupby("department")["salary"].describe())

# TODO: try groupby + filter — filter groups that meet some condition
# df.groupby("department").filter(lambda x: len(x) >= 3)
# TODO: try groupby + apply with a custom function
