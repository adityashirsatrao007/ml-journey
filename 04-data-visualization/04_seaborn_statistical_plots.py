import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd

# seaborn makes statistical plots way easier than raw matplotlib

# generate some sample data
np.random.seed(42)
n = 200
data = pd.DataFrame({
    'group': np.random.choice(['A', 'B', 'C', 'D'], n),
    'value': np.concatenate([
        np.random.normal(50, 10, 50),
        np.random.normal(60, 15, 50),
        np.random.normal(45, 8, 50),
        np.random.normal(70, 12, 50)
    ]),
    'category': np.random.choice(['low', 'medium', 'high'], n)
})

print(data.head(10))
print(f"shape: {data.shape}")
print()

# boxplot — shows distribution + outliers nicely
plt.figure(figsize=(8, 5))
sns.boxplot(x='group', y='value', data=data, palette='Set2')
plt.title("boxplot by group — see the outliers?")
plt.savefig("boxplot.png")
plt.show()

# violinplot — like boxplot but shows the density too
plt.figure(figsize=(8, 5))
sns.violinplot(x='group', y='value', data=data, palette='muted', inner='quartile')
plt.title("violinplot — boxplot on steroids")
plt.savefig("violinplot.png")
plt.show()

# countplot — just counts per category
plt.figure(figsize=(7, 4))
sns.countplot(x='group', hue='category', data=data, palette='pastel')
plt.title("countplot — how many in each group x category")
plt.legend(title='category')
plt.savefig("countplot.png")
plt.show()

# pairplot — scatter matrix for all numeric columns
sample_df = data[['value', 'group', 'category']].copy()
sample_df['random_col'] = np.random.randn(len(sample_df))
sns.pairplot(sample_df, hue='group', palette='Dark2', diag_kind='kde')
plt.suptitle("pairplot — relationships everywhere", y=1.02)
plt.savefig("pairplot.png")
plt.show()

# TODO: try catplot which combines multiple plot types
# TODO: learn about FacetGrid for custom subplot grids
print("seaborn plots done! boxplot and violinplot are my go-to now.")
