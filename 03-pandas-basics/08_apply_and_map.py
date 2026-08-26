import pandas as pd
import numpy as np

# --- setup ---
df = pd.DataFrame({
    "product": ["laptop", "mouse", "keyboard", "monitor", "webcam"],
    "price": [55000, 450, 1200, 12000, 3500],
    "qty_sold": [10, 200, 150, 30, 80],
    "rating": [4.5, 4.2, 3.8, 4.7, 4.0],
})
print("original:")
print(df)

# --- map on Series ---
# map works element-wise on a Series

# map with a function
df["price_lakhs"] = df["price"].map(lambda x: round(x / 100000, 2))
print("\n--- price in lakhs (map + lambda) ---")
print(df[["product", "price", "price_lakhs"]])

# map with a dict
rating_labels = {4.5: "excellent", 4.2: "good", 3.8: "average", 4.7: "excellent", 4.0: "good"}
df["rating_label"] = df["rating"].map(rating_labels)
print("\n--- rating labels (map + dict) ---")
print(df[["product", "rating", "rating_label"]])

# --- apply on Series ---
# apply is similar to map but can work row-wise or col-wise on DataFrames

df["revenue"] = df.apply(lambda row: row["price"] * row["qty_sold"], axis=1)
print("\n--- revenue (apply row-wise) ---")
print(df[["product", "price", "qty_sold", "revenue"]])

# apply on a single column
def format_currency(amount):
    return f"Rs. {amount:,.0f}"

df["price_formatted"] = df["price"].apply(format_currency)
print("\n--- formatted prices ---")
print(df[["product", "price_formatted"]])

# --- apply on DataFrame (column-wise by default) ---
# axis=0 means apply function to each column
numeric_cols = ["price", "qty_sold", "rating"]
print("\n--- column-wise stats via apply ---")
print(df[numeric_cols].apply(np.mean))

# axis=1 means apply function to each row
def describe_row(row):
    return f"{row['product']}: {row['qty_sold']} sold at {format_currency(row['price'])}"

df["description"] = df.apply(describe_row, axis=1)
print("\n--- row descriptions ---")
print(df[["description"]])

# --- np.where (vectorized if-else) ---
# faster than apply for simple conditions
df["expensive"] = np.where(df["price"] > 5000, "yes", "no")
print("\n--- expensive flag ---")
print(df[["product", "price", "expensive"]])

# --- np.select for multiple conditions ---
conditions = [
    df["rating"] >= 4.5,
    df["rating"] >= 4.0,
    df["rating"] < 4.0,
]
choices = ["top-rated", "good", "needs-work"]
df["quality"] = np.select(conditions, choices, default="unknown")
print("\n--- quality tiers ---")
print(df[["product", "rating", "quality"]])

# TODO: apply is slow on big data — prefer vectorized ops when possible
# TODO: applymap was deprecated in newer pandas, use df.map() instead
# TODO: explore df.pipe() for chaining multiple operations
