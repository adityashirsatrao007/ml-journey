import numpy as np
from scipy import stats

# correlation measures linear relationship between two variables
# correlation does NOT imply causation
# ice cream sales and drowning deaths are correlated (both go up in summer)
# but ice cream doesn't cause drowning!

# --- pearson correlation ---
# measures linear relationship, ranges from -1 to 1
# assumes both variables are normally distributed
def pearson_manual(x, y):
    """manual pearson correlation coefficient"""
    n = len(x)
    mean_x, mean_y = np.mean(x), np.mean(y)
    
    numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    denom_x = sum((xi - mean_x) ** 2 for xi in x) ** 0.5
    denom_y = sum((yi - mean_y) ** 2 for yi in y) ** 0.5
    
    return numerator / (denom_x * denom_y)

np.random.seed(42)
# positive correlation
x = np.random.normal(0, 1, 100)
y = 2 * x + np.random.normal(0, 0.5, 100)

r_manual = pearson_manual(x, y)
r_numpy, p_value = stats.pearsonr(x, y)

print("=== pearson correlation ===")
print(f"manual: {r_manual:.6f}")
print(f"scipy:  {r_numpy:.6f}")
print(f"p-value: {p_value:.6e}")
print(f"r² = {r_numpy**2:.4f} — {r_numpy**2*100:.1f}% of variance in y explained by x")

# negative correlation
z = -3 * x + np.random.normal(0, 0.5, 100)
r_neg = stats.pearsonr(x, z)[0]
print(f"\nnegative correlation: {r_neg:.4f}")

# no correlation
w = np.random.normal(0, 1, 100)
r_none = stats.pearsonr(x, w)[0]
print(f"no correlation: {r_none:.4f}")

# --- spearman correlation ---
# based on ranks, not raw values
# robust to outliers and non-linear monotonic relationships
print("\n=== spearman correlation ===")

# create data with an outlier
x_rank = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 100])
y_rank = np.array([2, 4, 5, 7, 8, 9, 10, 12, 13, 14])

r_pearson = stats.pearsonr(x_rank, y_rank)[0]
r_spearman = stats.spearmanr(x_rank, y_rank)[0]
print(f"with outlier (100):")
print(f"  pearson: {r_pearson:.4f} <- pulled down by outlier")
print(f"  spearman: {r_spearman:.4f} <- robust to outlier")

# nonlinear but monotonic relationship
x_mono = np.linspace(0, 10, 50)
y_mono = np.exp(x_mono) + np.random.normal(0, 10, 50)
r_pearson_mono = stats.pearsonr(x_mono, y_mono)[0]
r_spearman_mono = stats.spearmanr(x_mono, y_mono)[0]
print(f"\nexponential relationship (nonlinear but monotonic):")
print(f"  pearson: {r_pearson_mono:.4f} <- only captures linear")
print(f"  spearman: {r_spearman_mono:.4f} <- captures monotonic")

# --- correlation != causation ---
print("\n=== why correlation != causation ===")
print("examples of correlated but NOT causal relationships:")
print("1. ice cream sales ↔ drowning deaths (confounding: summer)")
print("2. shoe size ↔ reading ability (confounding: age)")
print("3. coffee consumption ↔ heart disease (confounding: lifestyle)")
print("4. pirates ↔ global temperature (spurious correlation)")

# spurious correlation demo
np.random.seed(42)
years = np.arange(1900, 2000)
# completely unrelated things that happen to correlate
us_divorce_rate = np.random.normal(5, 1, 100).cumsum() * 0.01 + 4
cheese_consumption = np.random.normal(30, 2, 100).cumsum() * 0.1 + 10
r_spurious = stats.pearsonr(us_divorce_rate, cheese_consumption)[0]
print(f"\ncorrelation between US divorce rate and cheese consumption: {r_spurious:.4f}")
print("clearly cheese doesn't cause divorce!")

# TODO: implement partial correlation
# TODO: add mutual information (captures non-linear relationships)
# TODO: implement causal inference basics (do-calculus?)
