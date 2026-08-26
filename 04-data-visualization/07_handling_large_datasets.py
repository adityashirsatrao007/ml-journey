import matplotlib.pyplot as plt
import numpy as np

# handling large datasets — matplotlib chokes on millions of points

# the problem: too many points in a scatter plot
np.random.seed(42)
n_large = 50000
x_large = np.random.randn(n_large)
y_large = 0.5 * x_large + np.random.randn(n_large) * 0.8

# this looks like a blob — not useful
plt.figure(figsize=(8, 6))
plt.scatter(x_large, y_large, s=1, alpha=0.1, c='blue')
plt.title(f"regular scatter with {n_large:,} points — just a blob")
plt.savefig("large_scatter_bad.png")
plt.show()

# hexbin plot — bins points into hexagons, way better for density
plt.figure(figsize=(9, 6))
plt.hexbin(x_large, y_large, gridsize=40, cmap='YlOrRd', mincnt=1)
plt.colorbar(label='count')
plt.title(f"hexbin plot — see the density now?")
plt.savefig("hexbin_plot.png")
plt.show()

# KDE / density plot — smooth representation
from scipy.stats import gaussian_kde

# compute density
xy = np.vstack([x_large, y_large])
density = gaussian_kde(xy)(xy)

# sort by density so densest points are on top
idx = density.argsort()
x_sorted, y_sorted, d_sorted = x_large[idx], y_large[idx], density[idx]

plt.figure(figsize=(9, 6))
plt.scatter(x_sorted, y_sorted, c=d_sorted, s=1, cmap='inferno')
plt.colorbar(label='density')
plt.title("density scatter — sorted by density")
plt.savefig("density_scatter.png")
plt.show()

# sampling — sometimes just use fewer points
sample_idx = np.random.choice(n_large, 5000, replace=False)
x_sample = x_large[sample_idx]
y_sample = y_large[sample_idx]

plt.figure(figsize=(8, 6))
plt.scatter(x_sample, y_sample, s=10, alpha=0.5, c='teal')
plt.title(f"sampled {len(x_sample):,} points from {n_large:,} — same pattern, faster")
plt.savefig("sampled_scatter.png")
plt.show()

# 2D histogram as alternative
plt.figure(figsize=(9, 6))
plt.hist2d(x_large, y_large, bins=80, cmap='Blues')
plt.colorbar(label='count')
plt.title("2D histogram — hexbin's cousin")
plt.savefig("hist2d_plot.png")
plt.show()

# TODO: try datashader for even bigger datasets (millions+)
# TODO: explore plotting with pandas .plot(kind='hexbin')
print("large dataset plotting done! hexbin is a lifesaver.")
