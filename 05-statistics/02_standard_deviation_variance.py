import numpy as np

# variance and standard deviation - how spread out is the data?
# variance = average of squared differences from mean
# std dev = sqrt(variance) - back in original units

def variance_manual(data, population=True):
    """population vs sample variance matters!
    
    population: divide by N
    sample: divide by N-1 (Bessel's correction)
    sample variance is always larger - it corrects for underestimation
    """
    n = len(data)
    mean = sum(data) / n
    # sum of squared differences from mean
    squared_diffs = [(x - mean) ** 2 for x in data]
    if population:
        return sum(squared_diffs) / n
    else:
        return sum(squared_diffs) / (n - 1)

def std_dev_manual(data, population=True):
    """square root of variance"""
    return variance_manual(data, population) ** 0.5

# test data
data = [10, 12, 23, 23, 16, 23, 21, 16]
print(f"data: {data}")
print(f"mean: {sum(data)/len(data):.2f}")

# population variance/std
print(f"\npopulation variance (manual): {variance_manual(data, population=True):.4f}")
print(f"population variance (numpy): {np.var(data, ddof=0):.4f}")
print(f"population std (manual): {std_dev_manual(data, population=True):.4f}")
print(f"population std (numpy): {np.std(data, ddof=0):.4f}")

# sample variance/std
print(f"\nsample variance (manual): {variance_manual(data, population=False):.4f}")
print(f"sample variance (numpy): {np.var(data, ddof=1):.4f}")
print(f"sample std (manual): {std_dev_manual(data, population=False):.4f}")
print(f"sample std (numpy): {np.std(data, ddof=1):.4f}")

# ddof = delta degrees of freedom
# ddof=0 is population (default in numpy)
# ddof=1 is sample (what pandas uses by default)

print(f"\n--- ddof explanation ---")
print(f"N = {len(data)}")
print(f"population divisor: N = {len(data)}")
print(f"sample divisor: N-1 = {len(data)-1}")
print(f"ratio: {len(data)/(len(data)-1):.4f} <- sample is {((len(data)/(len(data)-1))-1)*100:.1f}% larger")

# why does this matter in ML?
# if you're normalizing features on your ENTIRE dataset, use population
# if you're estimating from a subset, use sample
# sklearn StandardScaler uses population variance (ddof=0) by default

# TODO: write a function that shows how std dev changes with sample size
# as N grows, sample std converges to population std
