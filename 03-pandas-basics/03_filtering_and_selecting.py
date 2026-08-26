import pandas as pd

# --- setup ---
data = {
    "name": ["rohan", "priya", "amit", "neha", "vikram", "sonal"],
    "age": [22, 25, 23, 21, 28, 24],
    "city": ["pune", "mumbai", "pune", "delhi", "mumbai", "pune"],
    "salary": [45000, 55000, 48000, 42000, 62000, 51000],
}
df = pd.DataFrame(data)
print("full dataframe:")
print(df)

# --- column selection ---

# single column -> returns Series
print("\n--- names ---")
print(df["name"])

# multiple columns -> returns DataFrame
print("\n--- name and salary ---")
print(df[["name", "salary"]])

# --- loc (label-based) ---

print("\n--- loc: row 0, all cols ---")
print(df.loc[0])

print("\n--- loc: rows 1-3, name+city ---")
print(df.loc[1:3, ["name", "city"]])

# --- iloc (integer position based) ---

print("\n--- iloc: first 2 rows ---")
print(df.iloc[:2])

print("\n--- iloc: row 0, col 1 ---")
print(df.iloc[0, 1])  # age of first person

# --- boolean indexing (the good stuff) ---

pune_mask = df["city"] == "pune"
print("\n--- pune filter ---")
print(df[pune_mask])

# same thing in one line
print("\n--- salary > 50k ---")
print(df[df["salary"] > 50000])

# multiple conditions — use & and | not 'and'/'or'
print("\n--- pune AND salary > 47k ---")
print(df[(df["city"] == "pune") & (df["salary"] > 47000)])

# negation
print("\n--- NOT delhi ---")
print(df[df["city"] != "delhi"])

# isin
print("\n--- cities in pune or mumbai ---")
print(df[df["city"].isin(["pune", "mumbai"])])

# --- assigning filtered results ---

# this creates a copy, modifying df_copy wont affect df
df_copy = df[df["salary"] > 50000].copy()
df_copy["bonus"] = df_copy["salary"] * 0.1
print("\n--- high earners with bonus ---")
print(df_copy)

# TODO: practice query() method — df.query("salary > 50000 and city == 'pune'")
# TODO: try .loc with boolean mask too, slightly different syntax
