import matplotlib.pyplot as plt
import numpy as np

# scatter with color and size — makes plots way more informative

n = 200
x = np.random.randn(n)
y = 0.8 * x + np.random.randn(n) * 0.6
colors = x + y  # third dimension via color
sizes = np.abs(np.random.randn(n)) * 100 + 20  # fourth dimension via size

plt.figure(figsize=(9, 6))
scatter = plt.scatter(x, y, c=colors, s=sizes, alpha=0.6, cmap='viridis', edgecolors='gray')
plt.colorbar(scatter, label='color value')
plt.title("scatter with color and size mapping")
plt.xlabel("x")
plt.ylabel("y")
plt.savefig("scatter_color_size.png")
plt.show()

# correlation heatmap — super useful for EDA
np.random.seed(42)
features = {
    'age': np.random.randint(18, 65, 100),
    'income': np.random.randint(20000, 120000, 100),
    'score': np.random.randint(50, 100, 100),
    'hours': np.random.uniform(0, 10, 100),
    'purchases': np.random.randint(0, 30, 100)
}

# manually build correlation matrix
import pandas as pd
df = pd.DataFrame(features)
corr_matrix = df.corr()

print("correlation matrix:")
print(corr_matrix)
print()

# plot the heatmap
plt.figure(figsize=(8, 6))
plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label='correlation')

# put labels on axes
feature_names = list(features.keys())
plt.xticks(range(len(feature_names)), feature_names, rotation=45, ha='right')
plt.yticks(range(len(feature_names)), feature_names)

# add correlation values as text
for i in range(len(feature_names)):
    for j in range(len(feature_names)):
        val = corr_matrix.iloc[i, j]
        color = 'white' if abs(val) > 0.5 else 'black'
        plt.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=10)

plt.title("correlation heatmap — which features are related?")
plt.tight_layout()
plt.savefig("heatmap.png")
plt.show()

# TODO: try seaborn heatmap — it's way prettier than plt.imshow
# TODO: mask the upper triangle since it's redundant
print("heatmap done! this is genuinely useful for finding patterns.")
