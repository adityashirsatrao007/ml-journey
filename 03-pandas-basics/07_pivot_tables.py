import pandas as pd

# --- setup: messy long-format data ---
sales = pd.DataFrame({
    "quarter": ["Q1", "Q1", "Q1", "Q2", "Q2", "Q2", "Q3", "Q3", "Q3"],
    "region": ["north", "south", "north", "south", "north", "south", "north", "south", "north"],
    "product": ["A", "A", "B", "B", "A", "A", "B", "B", "A"],
    "revenue": [100, 150, 200, 180, 120, 160, 220, 190, 130],
})
print("original sales data:")
print(sales)

# --- pivot (reshape long -> wide) ---
print("\n--- pivot: revenue by quarter x region ---")
pivoted = sales.pivot(index="quarter", columns="region", values="revenue")
print(pivoted)

# pivot with product dimension too
print("\n--- pivot: quarter x region, grouped by product ---")
pivoted2 = sales.pivot(index="quarter", columns=["region", "product"], values="revenue")
print(pivoted2)

# --- pivot_table (like pivot but handles duplicates with aggfunc) ---
print("\n--- pivot_table: avg revenue by quarter x region ---")
pt = pd.pivot_table(sales, values="revenue", index="quarter", columns="region", aggfunc="mean")
print(pt)

# multiple values
print("\n--- pivot_table with sum and count ---")
pt2 = pd.pivot_table(sales, values="revenue", index="quarter", columns="region",
                     aggfunc=["sum", "count"])
print(pt2)

# add margins (totals)
print("\n--- pivot_table with margins ---")
pt3 = pd.pivot_table(sales, values="revenue", index="quarter", columns="region",
                     aggfunc="sum", margins=True, margins_name="total")
print(pt3)

# --- melt (wide -> long, reverse of pivot) ---
wide_df = pd.DataFrame({
    "name": ["rohan", "priya", "amit"],
    "math": [88, 92, 75],
    "science": [90, 85, 70],
    "english": [78, 95, 80],
})
print("\n--- wide format ---")
print(wide_df)

melted = pd.melt(wide_df, id_vars=["name"], var_name="subject", value_name="score")
print("\n--- melted (long format) ---")
print(melted)

# --- stack / unstack ---

# unstack is basically pivot for multiindex
print("\n--- unstack ---")
grouped = sales.groupby(["quarter", "region"])["revenue"].sum()
print("before unstack:")
print(grouped)
print("\nafter unstack:")
print(grouped.unstack(level="region"))

# stack is reverse
print("\n--- stack (wide back to long) ---")
if hasattr(pivoted, "columns"):
    stacked = pivoted.stack()
    print(stacked)

# TODO: pivot_table fill_value param fills NaN after pivot
# TODO: for time series, try pd.crosstab() too — like pivot_table but for frequency counts
