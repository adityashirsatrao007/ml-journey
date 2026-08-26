import matplotlib.pyplot as plt
import numpy as np

# subplots — how to put multiple plots in one figure

x = np.linspace(0, 2 * np.pi, 100)

# simple 2x2 grid
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# top-left: sine
axes[0, 0].plot(x, np.sin(x), 'b-')
axes[0, 0].set_title("sin(x)")

# top-right: cosine
axes[0, 1].plot(x, np.cos(x), 'r-')
axes[0, 1].set_title("cos(x)")

# bottom-left: tangent (clip it because it goes to infinity)
y_tan = np.tan(x)
y_tan[np.abs(y_tan) > 5] = np.nan  # clip big values
axes[1, 0].plot(x, y_tan, 'g-')
axes[1, 0].set_title("tan(x) — clipped")

# bottom-right: histogram
data = np.random.normal(0, 1, 500)
axes[1, 1].hist(data, bins=25, color='orange', edgecolor='black')
axes[1, 1].set_title("random normal")

plt.tight_layout()
plt.savefig("subplots_2x2.png")
plt.show()

# gridspec — for more control over layout
from matplotlib.gridspec import GridSpec

fig = plt.figure(figsize=(12, 6))
gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

# big plot on top spanning 2 columns
ax_big = fig.add_subplot(gs[0, :])
ax_big.plot(x, np.sin(x) * np.cos(x), 'purple')
ax_big.set_title("sin(x) * cos(x) — the big one")

# smaller plots below
ax1 = fig.add_subplot(gs[1, 0])
ax1.bar(['a', 'b', 'c'], [10, 20, 15], color='teal')
ax1.set_title("tiny bar chart")

ax2 = fig.add_subplot(gs[1, 1])
ax2.scatter(np.random.randn(50), np.random.randn(50), c='crimson', s=30)
ax2.set_title("tiny scatter")

ax3 = fig.add_subplot(gs[1, 2])
ax3.hist(np.random.exponential(2, 200), bins=20, color='gold', edgecolor='black')
ax3.set_title("tiny histogram")

plt.savefig("gridspec_layout.png")
plt.show()

# TODO: learn about constrained_layout vs tight_layout
# NOTE: tight_layout() saves so many headaches with overlapping labels
print("subplots done! gridspec is really powerful actually.")
