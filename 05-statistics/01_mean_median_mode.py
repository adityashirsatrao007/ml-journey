import numpy as np
from collections import Counter

# mean, median, mode - the basics of central tendency
# each one tells you something different about the data

def mean_manual(data):
    """simple average - sum / count"""
    return sum(data) / len(data)

def median_manual(data):
    """middle value when sorted. handles even/odd lengths"""
    sorted_data = sorted(data)
    n = len(sorted_data)
    mid = n // 2
    if n % 2 == 1:
        return sorted_data[mid]
    else:
        # even number of elements, average the two middle ones
        return (sorted_data[mid - 1] + sorted_data[mid]) / 2

def mode_manual(data):
    """most frequent value. can return multiple if tie"""
    counts = Counter(data)
    max_count = max(counts.values())
    modes = [k for k, v in counts.items() if v == max_count]
    return modes  # returns list because there can be multiple modes

# --- let's test with some data ---
data = [1, 2, 3, 4, 5, 5, 5, 6, 7, 8]
print(f"data: {data}")
print(f"mean (manual): {mean_manual(data):.4f}")
print(f"mean (numpy): {np.mean(data):.4f}")
print(f"median (manual): {median_manual(data)}")
print(f"median (numpy): {np.median(data)}")
print(f"mode (manual): {mode_manual(data)}")

# edge case: even length for median
even_data = [1, 2, 3, 4, 5, 6]
print(f"\neven length data: {even_data}")
print(f"median (manual): {median_manual(even_data)}")
print(f"median (numpy): {np.median(even_data)}")

# edge case: multimodal (multiple modes)
multi_modal = [1, 1, 2, 2, 3]
print(f"\nmultimodal data: {multi_modal}")
print(f"mode (manual): {mode_manual(multi_modal)}")

# when to use what:
# mean - good for symmetric distributions, but sensitive to outliers
# median - robust to outliers, use when data is skewed
# mode - only for categorical/discrete data, or when you want "most common"

# what happens with outliers?
outlier_data = [1, 2, 3, 4, 5, 100]
print(f"\ndata with outlier: {outlier_data}")
print(f"mean: {mean_manual(outlier_data):.2f} <- pulled by outlier")
print(f"median: {median_manual(outlier_data)} <- robust to outlier")

# TODO: implement trimmed mean - removes top/bottom k% before averaging
# useful when you have extreme outliers but don't want to discard the median entirely
