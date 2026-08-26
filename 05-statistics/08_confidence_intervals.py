import numpy as np
from scipy import stats

# confidence interval: range where the true parameter likely falls
# "95% CI" means if we repeated the experiment many times,
# 95% of the intervals would contain the true value
# it's NOT a probability statement about the parameter itself

# --- confidence interval using normal approximation ---
def ci_normal(data, confidence=0.95):
    """z-interval: assumes population std dev is known
    or sample size is large (n > 30)"""
    n = len(data)
    mean = np.mean(data)
    se = np.std(data, ddof=1) / np.sqrt(n)  # standard error
    
    z = stats.norm.ppf((1 + confidence) / 2)
    margin = z * se
    return mean - margin, mean, mean + margin

# --- confidence interval using t-distribution ---
def ci_t(data, confidence=0.95):
    """t-interval: better for small samples, unknown population std
    t-distribution has fatter tails than normal for small n"""
    n = len(data)
    mean = np.mean(data)
    se = np.std(data, ddof=1) / np.sqrt(n)
    
    t = stats.t.ppf((1 + confidence) / 2, df=n-1)
    margin = t * se
    return mean - margin, mean, mean + margin

np.random.seed(42)
# small sample to show t vs z difference
small_sample = np.random.normal(50, 10, 15)
print("=== small sample (n=15) ===")
print(f"sample mean: {np.mean(small_sample):.2f}")
print(f"sample std: {np.std(small_sample, ddof=1):.2f}")

for conf in [0.90, 0.95, 0.99]:
    low_z, mean, high_z = ci_normal(small_sample, conf)
    low_t, _, high_t = ci_t(small_sample, conf)
    print(f"\n{conf*100:.0f}% CI:")
    print(f"  z-interval: ({low_z:.2f}, {high_z:.2f})")
    print(f"  t-interval: ({low_t:.2f}, {high_t:.2f}) <- wider, more conservative")

# large sample - t converges to normal
print("\n=== large sample (n=500) ===")
large_sample = np.random.normal(50, 10, 500)
low_z, mean_z, high_z = ci_normal(large_sample, 0.95)
low_t, mean_t, high_t = ci_t(large_sample, 0.95)
print(f"z-interval: ({low_z:.4f}, {high_z:.4f})")
print(f"t-interval: ({low_t:.4f}, {high_t:.4f})")
print("see? they converge as n grows")

# --- bootstrap confidence interval ---
def bootstrap_ci(data, confidence=0.95, n_bootstrap=10000):
    """non-parametric: no assumption about distribution
    resample with replacement, compute statistic many times"""
    n = len(data)
    bootstrap_means = []
    
    for _ in range(n_bootstrap):
        resample = np.random.choice(data, size=n, replace=True)
        bootstrap_means.append(np.mean(resample))
    
    bootstrap_means = np.array(bootstrap_means)
    alpha = 1 - confidence
    low = np.percentile(bootstrap_means, 100 * alpha / 2)
    high = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))
    return low, np.mean(data), high

print("\n=== bootstrap confidence interval ===")
skewed_data = np.random.exponential(2, 30)  # skewed, not normal
print(f"data is skewed (exponential distribution)")
print(f"mean: {np.mean(skewed_data):.2f}")

# parametric vs bootstrap
low_t, mean_t, high_t = ci_t(skewed_data, 0.95)
low_b, mean_b, high_b = bootstrap_ci(skewed_data, 0.95)
print(f"t-interval: ({low_t:.2f}, {high_t:.2f}) <- assumes normality")
print(f"bootstrap:  ({low_b:.2f}, {high_b:.2f}) <- no normality assumption")
print("bootstrap is more reliable for skewed data")

# --- simulation to show CI coverage ---
print("\n=== CI coverage simulation ===")
np.random.seed(42)
true_mean = 100
true_std = 15
n_simulations = 1000
n_sample = 30
coverage = 0

for _ in range(n_simulations):
    sample = np.random.normal(true_mean, true_std, n_sample)
    low, _, high = ci_t(sample, 0.95)
    if low <= true_mean <= high:
        coverage += 1

print(f"true mean: {true_mean}")
print(f"95% CI coverage over {n_simulations} simulations: {coverage/n_simulations*100:.1f}%")
print("should be close to 95% — that's what 95% confidence means!")

# --- interpretation ---
print("\n=== how to interpret CIs ===")
print("WRONG: 'there's a 95% chance the true mean is in this interval'")
print("RIGHT: 'if we repeated this experiment, 95% of intervals would contain the true mean'")
print("WRONG: 'the interval tells us about the distribution of the data'")
print("RIGHT: 'the interval tells us about uncertainty in our estimate of the parameter'")

# TODO: add prediction intervals (wider, predicts where a NEW observation falls)
# TODO: implement Bayesian credible interval
# TODO: add Bonferroni correction for multiple intervals
