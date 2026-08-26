import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer

# creating messy data with missing values
data = {
    'age': [25, 30, np.nan, 45, 35, np.nan, 28, 50],
    'salary': [50000, np.nan, 65000, np.nan, 58000, 72000, np.nan, 80000],
    'department': ['IT', 'HR', 'IT', np.nan, 'HR', 'IT', 'IT', np.nan],
    'experience': [2, 5, np.nan, 15, 8, 12, 3, np.nan]
}

df = pd.DataFrame(data)
print("=== original data ===")
print(df)
print(f"\nmissing values:\n{df.isnull().sum()}")

# ---- method 1: dropna ----
print("\n--- drop rows with any null ---")
print(df.dropna())

print("\n--- drop rows where all values are null ---")
print(df.dropna(how='all'))

print("\n--- drop rows with less than 3 non-null values ---")
print(df.dropna(thresh=3))

# ---- method 2: fillna with different strategies ----
df_fill = df.copy()

# fill numeric with mean
df_fill['age'] = df_fill['age'].fillna(df_fill['age'].mean())
print(f"\nafter filling age with mean: {df_fill['age'].values}")

# fill numeric with median
df_fill['salary'] = df_fill['salary'].fillna(df_fill['salary'].median())

# fill categorical with mode
mode_val = df_fill['department'].mode()[0]
df_fill['department'] = df_fill['department'].fillna(mode_val)

# fill with a specific value
df_fill['experience'] = df_fill['experience'].fillna(0)

print("\n--- after fillna ---")
print(df_fill)

# ---- method 3: interpolate (linear) ----
df_interp = df.copy()
df_interp['age'] = df_interp['age'].interpolate(method='linear')
df_interp['experience'] = df_interp['experience'].interpolate(method='linear')
print("\n--- after interpolation (age) ---")
print(df_interp['age'].values)

# ---- method 4: sklearn SimpleImputer ----
print("\n--- sklearn SimpleImputer ---")
imputer_mean = SimpleImputer(strategy='mean')
age_imputed = imputer_mean.fit_transform(df[['age']])
print(f"age (mean imputed): {age_imputed.flatten()}")

imputer_median = SimpleImputer(strategy='median')
salary_imputed = imputer_median.fit_transform(df[['salary']])
print(f"salary (median imputed): {salary_imputed.flatten()}")

imputer_mode = SimpleImputer(strategy='most_frequent')
dept_imputed = imputer_mode.fit_transform(df[['department']])
print(f"department (mode imputed): {dept_imputed.flatten()}")

# ---- method 5: KNN imputer (uses nearest neighbors) ----
print("\n--- KNN imputer ---")
# KNN needs all numeric data
knn_data = df[['age', 'salary', 'experience']].copy()
knn_imputer = KNNImputer(n_neighbors=2)
knn_result = knn_imputer.fit_transform(knn_data)
print(pd.DataFrame(knn_result, columns=['age', 'salary', 'experience']))

# ---- quick tip: which strategy to use? ----
print("\n--- quick guide ---")
print("mean: good for normally distributed data")
print("median: better when data has outliers")
print("mode: for categorical columns")
print("interpolate: good for time series / sequential data")
print("KNN: most accurate but slower, uses feature relationships")

# TODO: try different n_neighbors for KNN imputer and compare results
# TODO: what happens if you have >30% missing data? at some point you should just drop the column
