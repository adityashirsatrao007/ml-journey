import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

# sample data with different scales
np.random.seed(42)
data = {
    'age': [25, 30, 35, 40, 45, 50, 55, 28, 33, 42],
    'salary': [50000, 60000, 75000, 90000, 120000, 95000, 110000, 55000, 68000, 105000],
    'score': [65, 70, 75, 80, 85, 90, 95, 68, 72, 88],
    'purchases': [5, 12, 8, 20, 15, 25, 30, 7, 10, 22]
}

df = pd.DataFrame(data)
print("=== original data ===")
print(df)
print(f"\nranges:\n{df.min()} to {df.max()}")

# ---- method 1: MinMaxScaler (0 to 1) ----
print("\n--- MinMaxScaler ---")
mm = MinMaxScaler()
df_mm = pd.DataFrame(mm.fit_transform(df), columns=df.columns)
print(df_mm)
# use when: you need bounded values, neural networks, KNN
# problem: sensitive to outliers

# ---- method 2: StandardScaler (mean=0, std=1) ----
print("\n--- StandardScaler ---")
ss = StandardScaler()
df_ss = pd.DataFrame(ss.fit_transform(df), columns=df.columns)
print(df_ss)
print(f"\nmeans (should be ~0): {df_ss.mean().values}")
print(f"stds (should be ~1): {df_ss.std().values}")
# use when: most ML algorithms (logistic regression, SVM, PCA)
# works best when data is roughly normally distributed

# ---- method 3: RobustScaler (uses median and IQR) ----
print("\n--- RobustScaler ---")
rs = RobustScaler()
df_rs = pd.DataFrame(rs.fit_transform(df), columns=df.columns)
print(df_rs)
# use when: data has outliers (salary data, etc.)
# ignores outliers by using median instead of mean

# ---- manual implementation: MinMax ----
print("\n--- manual MinMax ---")
manual_mm = (df - df.min()) / (df.max() - df.min())
print(manual_mm.head())

# ---- manual implementation: Z-score (StandardScaler) ----
print("\n--- manual Z-score ---")
manual_z = (df - df.mean()) / df.std()
print(manual_z.head())

# ---- visual comparison ----
print("\n--- comparing age column ---")
comparison = pd.DataFrame({
    'original': df['age'],
    'minmax': df_mm['age'],
    'standard': df_ss['age'],
    'robust': df_rs['age']
})
print(comparison)

# ---- adding an outlier and seeing the effect ----
print("\n--- with outlier (age=100) ---")
df_outlier = df.copy()
df_outlier.loc[10] = [100, 50000, 65, 5]  # adding outlier

mm_outlier = MinMaxScaler()
ss_outlier = StandardScaler()
rs_outlier = RobustScaler()

result = pd.DataFrame({
    'minmax_age': mm_outlier.fit_transform(df_outlier[['age']]).flatten(),
    'standard_age': ss_outlier.fit_transform(df_outlier[['age']]).flatten(),
    'robust_age': rs_outlier.fit_transform(df_outlier[['age']]).flatten(),
})
print(result)
# notice: MinMax and Standard get pulled by the outlier
# Robust stays stable because it uses median

# ---- when to use what ----
print("\n--- quick guide ---")
print("MinMaxScaler: neural nets, image pixels, when you need 0-1 range")
print("StandardScaler: SVM, logistic regression, PCA, most algorithms")
print("RobustScaler: when data has significant outliers")
print("No scaling: tree-based models (Random Forest, XGBoost) don't need it")

# TODO: try QuantileScaler for uniformly distributed data
# TODO: log transform for right-skewed data before scaling
