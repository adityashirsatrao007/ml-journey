import numpy as np
import matplotlib
matplotlib.use('Agg')  # no display, just save
import matplotlib.pyplot as plt
from math import factorial, exp, sqrt, pi

# distributions - the shape of your data
# knowing the distribution helps you pick the right ML model

# --- normal distribution (gaussian) ---
# the bell curve. most natural phenomena follow this
# defined by mean (mu) and std dev (sigma)
def normal_pdf(x, mu, sigma):
    """probability density function for normal distribution"""
    coeff = 1 / (sigma * sqrt(2 * pi))
    exponent = -((x - mu) ** 2) / (2 * sigma ** 2)
    return coeff * exp(exponent)

# compare with numpy
print("=== normal distribution ===")
x_values = np.linspace(-4, 4, 20)
manual = [normal_pdf(x, 0, 1) for x in x_values]
numpy_vals = (1/(np.sqrt(2*np.pi))) * np.exp(-0.5 * x_values**2)
print(f"manual[10] (x=0): {manual[10]:.6f}")
print(f"numpy[10]  (x=0): {numpy_vals[10]:.6f}")

# --- binomial distribution ---
# number of successes in n independent trials
# like flipping a coin n times and counting heads
def binomial_pmf(k, n, p):
    """probability mass function for binomial distribution"""
    # P(X=k) = C(n,k) * p^k * (1-p)^(n-k)
    comb = factorial(n) // (factorial(k) * factorial(n - k))
    return comb * (p ** k) * ((1 - p) ** (n - k))

print("\n=== binomial distribution ===")
n, p = 10, 0.5  # 10 coin flips, fair coin
k_values = range(n + 1)
manual_bi = [binomial_pmf(k, n, p) for k in k_values]
# numpy way
from scipy.stats import binom
numpy_bi = binom.pmf(k_values, n, p)
print(f"manual P(X=5): {manual_bi[5]:.6f}")
print(f"numpy  P(X=5): {numpy_bi[5]:.6f}")

# --- poisson distribution ---
# number of events in a fixed interval (time, area, etc)
# like how many customers arrive per hour
def poisson_pmf(k, lam):
    """probability mass function for poisson distribution"""
    # P(X=k) = (lambda^k * e^(-lambda)) / k!
    return (lam ** k) * exp(-lam) / factorial(k)

print("\n=== poisson distribution ===")
lam = 3  # average 3 events per interval
k_values = range(0, 11)
manual_poi = [poisson_pmf(k, lam) for k in k_values]
# numpy
from scipy.stats import poisson as poisson_dist
numpy_poi = poisson_dist.pmf(k_values, lam)
print(f"manual P(X=3 | lambda=3): {manual_poi[3]:.6f}")
print(f"numpy  P(X=3 | lambda=3): {numpy_poi[3]:.6f}")

# --- plot all three ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# normal
x = np.linspace(-4, 4, 200)
axes[0].plot(x, (1/(np.sqrt(2*np.pi))) * np.exp(-0.5*x**2), 'b-', linewidth=2)
axes[0].set_title('Normal (mu=0, sigma=1)')
axes[0].set_xlabel('x')
axes[0].set_ylabel('density')
axes[0].grid(True, alpha=0.3)

# binomial
x = np.arange(0, 11)
axes[1].bar(x, binom.pmf(x, 10, 0.5), color='green', alpha=0.7)
axes[1].set_title('Binomial (n=10, p=0.5)')
axes[1].set_xlabel('k (successes)')
axes[1].set_ylabel('probability')
axes[1].grid(True, alpha=0.3)

# poisson
x = np.arange(0, 12)
axes[2].bar(x, poisson_dist.pmf(x, 3), color='red', alpha=0.7)
axes[2].set_title('Poisson (lambda=3)')
axes[2].set_xlabel('k (events)')
axes[2].set_ylabel('probability')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('distributions.png', dpi=100)
print("\nplot saved to distributions.png")

# key insight: binomial approximates normal when n is large
# and poisson approximates normal when lambda is large
# this is the central limit theorem in action

# TODO: add exponential distribution
# TODO: add chi-squared distribution
# TODO: implement CDF (cumulative distribution function) for each
