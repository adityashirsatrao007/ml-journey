import pandas as pd
import numpy as np
from scipy import stats

# data with outliers
np.random.seed(42)
normal_data = np.random.randn(50) * 10 + 50
normal_data[5] = 150   # outlier
normal_data[12] = -30   # outlier
normal_data[30] = 200   # outlier
normal_data[45] = 10    # another outlier

df = pd.DataFrame({'value': normal_data})
print("=== data with outliers ===")
print(f"mean: {df['value'].mean():.2f}")
print(f"median: {df['value'].median():.2f}")
print(f"std: {df['value'].std():.2f}")
print(f"min: {df['value'].min():.2f}, max: {df['value'].max():.2f}")

# ---- method 1: IQR (interquartile range) ----
print("\n--- IQR method ---")
Q1 = df['value'].quantile(0.25)
Q3 = df['value'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print(f"Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
print(f"bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")

outliers_iqr = df[(df['value'] < lower_bound) | (df['value'] > upper_bound)]
print(f"outliers found: {len(outliers_iqr)}")
print(outliers_iqr)

# ---- method 2: Z-score ----
print("\n--- Z-score method ---")
z_scores = np.abs(stats.zscore(df['value']))
threshold = 2.5  # common threshold

outliers_z = df[z_scores > threshold]
print(f"threshold: {threshold} std deviations")
print(f"outliers found: {len(outliers_z)}")
print(outliers_z)

# Z-score assumes normal distribution - won't work well on skewed data

# ---- method 3: modified Z-score (using median) ----
print("\n--- modified Z-score (MAD-based) ---")
median = df['value'].median()
mad = np.median(np.abs(df['value'] - median))  # median absolute deviation
modified_z = 0.6745 * (df['value'] - median) / mad  # 0.6745 is constant

outliers_mad = df[np.abs(modified_z) > 3.5]
print(f"MAD: {mad:.2f}")
print(f"outliers found: {len(outliers_mad)}")
print(outliers_mad)
# more robust than regular Z-score because it uses median

# ---- method 4: visualization (boxplot concept) ----
print("\n--- boxplot data ---")
print(f"whiskers at: [{lower_bound:.2f}, {upper_bound:.2f}]")
print(f"Q1={Q1:.2f}, median={df['value'].median():.2f}, Q3={Q3:.2f}")
print("points outside whiskers = outliers")

# ---- handling outliers ----
print("\n--- how to handle outliers ---")

# option 1: remove them
df_clean = df[(df['value'] >= lower_bound) & (df['value'] <= upper_bound)]
print(f"after removing outliers: {len(df_clean)} rows (was {len(df)})")

# option 2: cap them (winsorization)
df_capped = df.copy()
df_capped['value'] = df_capped['value'].clip(lower=lower_bound, upper=upper_bound)
print(f"after capping: min={df_capped['value'].min():.2f}, max={df_capped['value'].max():.2f}")

# option 3: transform (log)
# only works for positive data
df_log = df.copy()
df_log['value'] = np.log1p(df_log['value'])  # log(1+x) to handle negatives
print(f"after log transform - range: [{df_log['value'].min():.2f}, {df_log['value'].max():.2f}]")

# option 4: replace with median
df_median = df.copy()
mask = (df_median['value'] < lower_bound) | (df_median['value'] > upper_bound)
df_median.loc[mask, 'value'] = df_median['value'].median()
print(f"replaced {mask.sum()} outliers with median")

# ---- isolation forest concept ----
print("\n--- isolation forest ---")
print("unsupervised algorithm that isolates anomalies")
print("anomalies are easier to isolate (fewer splits needed)")
print("implementation:")
print("  from sklearn.ensemble import IsolationForest")
print("  iso = IsolationForest(contamination=0.05)")
print("  predictions = iso.fit_predict(df)")
print("  # -1 = outlier, 1 = inlier")
print("\nwhy use it:")
print("- works with multi-dimensional data")
print("- no assumption about distribution")
print("- handles high-dimensional data well")

# ---- when to remove vs keep outliers ----
print("\n--- when to remove vs keep ---")
print("REMOVE:")
print("- data entry errors (age=-5, salary=999999)")
print("- measurement errors")
print("- clearly impossible values")
print("\nKEEP:")
print("- real extreme values (top performers, expensive purchases)")
print("- the outlier might be the most interesting data point")
print("- fraud detection: outliers ARE the target")

# TODO: try DBSCAN for outlier detection in multi-dimensional space
# TODO: implement Local Outlier Factor
# TODO: check if outliers are in all features or just one
