"""
feature creation — making new features from existing ones.
this is where domain knowledge actually matters.
"""
import pandas as pd
import numpy as np

np.random.seed(42)

# --- create sample data ---
n = 200
df = pd.DataFrame({
    'age': np.random.randint(18, 70, n),
    'income': np.random.normal(50000, 15000, n).clip(15000),
    'area_sqft': np.random.uniform(500, 3000, n),
    'price': np.random.uniform(100000, 800000, n),
    'birth_date': pd.date_range('1955-01-01', periods=n, freq='D'),
    'purchase_date': pd.date_range('2024-01-01', periods=n, freq='D'),
})

print("=== raw data ===")
print(df.head())
print(f"shape: {df.shape}")

# ============================================
# 1. math-based features (the easy stuff)
# ============================================

# price per square foot — super common in real estate
df['price_per_sqft'] = df['price'] / df['area_sqft']

# income to price ratio — can they afford it?
df['income_price_ratio'] = df['income'] / df['price']

# log transform income (it's usually skewed)
df['log_income'] = np.log1p(df['income'])

print("\n=== math features added ===")
print(df[['price', 'area_sqft', 'price_per_sqft', 'income_price_ratio']].head())

# ============================================
# 2. binning / age groups
# ============================================

# simple cut into groups
df['age_group'] = pd.cut(df['age'], bins=[0, 25, 40, 55, 100],
                         labels=['young', 'mid', 'senior', 'elderly'])

# income bins
df['income_bracket'] = pd.qcut(df['income'], q=4,
                               labels=['low', 'mid_low', 'mid_high', 'high'])

print("\n=== age groups ===")
print(df[['age', 'age_group']].head(10))

# ============================================
# 3. date features — extract everything
# ============================================

df['purchase_year'] = df['purchase_date'].dt.year
df['purchase_month'] = df['purchase_date'].dt.month
df['purchase_dayofweek'] = df['purchase_date'].dt.dayofweek  # 0=monday
df['purchase_quarter'] = df['purchase_date'].dt.quarter

# is_weekend is a classic
df['is_weekend'] = (df['purchase_dayofweek'] >= 5).astype(int)

# days since some reference point
df['days_since_2020'] = (df['purchase_date'] - pd.Timestamp('2020-01-01')).dt.days

print("\n=== date features ===")
print(df[['purchase_date', 'purchase_month', 'purchase_dayofweek', 'is_weekend']].head())

# ============================================
# 4. interaction features
# ============================================

# combine two features — sometimes more powerful than either alone
df['age_x_income'] = df['age'] * df['income']
df['area_x_price_sqft'] = df['area_sqft'] * df['price_per_sqft']

print("\n=== interaction features ===")
print(df[['age', 'income', 'age_x_income']].head())

# ============================================
# quick summary
# ============================================
print(f"\noriginal features: 6")
print(f"features after creation: {len(df.columns)}")
print("\nall columns:", list(df.columns))

# TODO: try target encoding for categorical features
# TODO: add polynomial features (next file covers this)
# TODO: check if any created features are redundant (high correlation)
