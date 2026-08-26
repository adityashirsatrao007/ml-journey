import numpy as np
from scipy import stats

# hypothesis testing - how to decide if something is "real" or just noise
# null hypothesis (H0): the default assumption, "nothing special"
# alternative hypothesis (H1): what you're testing for
# p-value: probability of seeing this data (or more extreme) if H0 is true
# if p-value < alpha (usually 0.05), reject H0

# --- one-sample t-test ---
# is this group's mean different from a known value?
print("=== one-sample t-test ===")
np.random.seed(42)
# claim: average IQ is 100. we sample 30 people.
sample = np.random.normal(105, 15, 30)  # true mean might be 105
print(f"sample mean: {np.mean(sample):.2f}")
print(f"sample std: {np.std(sample, ddof=1):.2f}")
print(f"sample size: {len(sample)}")

# manual t-test calculation
null_mean = 100
sample_mean = np.mean(sample)
sample_std = np.std(sample, ddof=1)
n = len(sample)
t_stat = (sample_mean - null_mean) / (sample_std / np.sqrt(n))
# degrees of freedom = n - 1
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n-1))

print(f"\nmanual t-statistic: {t_stat:.4f}")
print(f"manual p-value: {p_value:.4f}")

# scipy way
t_stat_scipy, p_value_scipy = stats.ttest_1samp(sample, null_mean)
print(f"scipy t-statistic: {t_stat_scipy:.4f}")
print(f"scipy p-value: {p_value_scipy:.4f}")

alpha = 0.05
if p_value < alpha:
    print(f"reject H0 (p={p_value:.4f} < {alpha})")
else:
    print(f"fail to reject H0 (p={p_value:.4f} >= {alpha})")

# --- two-sample t-test ---
# are these two groups different?
print("\n=== two-sample t-test ===")
group_a = np.random.normal(80, 10, 25)
group_b = np.random.normal(85, 12, 30)

print(f"group A: mean={np.mean(group_a):.2f}, std={np.std(group_a, ddof=1):.2f}")
print(f"group B: mean={np.mean(group_b):.2f}, std={np.std(group_b, ddof=1):.2f}")

# welch's t-test (doesn't assume equal variances)
t_stat_2, p_val_2 = stats.ttest_ind(group_a, group_b, equal_var=False)
print(f"t-statistic: {t_stat_2:.4f}")
print(f"p-value: {p_val_2:.4f}")
if p_val_2 < alpha:
    print("significant difference between groups!")
else:
    print("no significant difference")

# --- chi-square test ---
# is there a relationship between two categorical variables?
print("\n=== chi-square test ===")
# observed frequencies: prefer tea vs coffee by age group
observed = np.array([
    [50, 30],   # young: 50 tea, 30 coffee
    [30, 50],   # old: 30 tea, 50 coffee
])
print(f"observed:\n{observed}")

chi2_stat, p_val_chi2, dof, expected = stats.chi2_contingency(observed)
print(f"\nexpected frequencies:\n{expected}")
print(f"chi2 statistic: {chi2_stat:.4f}")
print(f"p-value: {p_val_chi2:.4f}")
print(f"degrees of freedom: {dof}")

# manual chi-square calculation
chi2_manual = np.sum((observed - expected) ** 2 / expected)
print(f"manual chi2: {chi2_manual:.4f}")

if p_val_chi2 < alpha:
    print("variables are NOT independent (reject H0)")
else:
    print("variables appear independent (fail to reject H0)")

# --- interpreting p-values ---
print("\n=== common misunderstandings ===")
print("WRONG: 'p=0.03 means there's a 97% chance the effect is real'")
print("RIGHT: 'if H0 were true, there's a 3% chance of seeing this data'")
print("WRONG: 'p=0.06 means there's no effect'")
print("RIGHT: 'we failed to detect an effect at alpha=0.05'")
print("WRONG: 'p=0.01 means the effect is large'")
print("RIGHT: 'p-value says nothing about effect size, only about evidence'")

# TODO: implement ANOVA (comparing 3+ groups)
# TODO: add power analysis - how much data do I need?
# TODO: implement Mann-Whitney U test (non-parametric alternative)
