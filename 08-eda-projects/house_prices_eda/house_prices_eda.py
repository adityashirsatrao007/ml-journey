import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# fake house prices data - 50 rows
np.random.seed(123)
n = 50

# locations affect price
location = np.random.choice(['downtown', 'suburb', 'rural'], size=n, p=[0.3, 0.5, 0.2])
area = np.where(location == 'downtown', np.random.normal(1200, 300, n),
       np.where(location == 'suburb', np.random.normal(1800, 400, n),
                np.random.normal(2500, 500, n)))
area = np.clip(area, 500, 5000).round(0)

bedrooms = np.random.choice([1, 2, 3, 4, 5], size=n, p=[0.1, 0.25, 0.35, 0.2, 0.1])
bathrooms = np.clip(np.random.poisson(1.5, n), 1, 4)

# age of house - older in rural areas
age = np.where(location == 'downtown', np.random.normal(30, 15, n),
      np.where(location == 'suburb', np.random.normal(15, 8, n),
               np.random.normal(40, 20, n)))
age = np.clip(age, 0, 100).round(0)

# price = f(area, bedrooms, bathrooms, age, location) + noise
price = (
    area * 150 +
    bedrooms * 15000 +
    bathrooms * 20000 -
    age * 1000 +
    np.where(location == 'downtown', 80000, np.where(location == 'suburb', 30000, -20000)) +
    np.random.normal(0, 25000, n)
)
price = np.clip(price, 50000, 800000).round(-3)  # round to nearest 1000

df = pd.DataFrame({
    'price': price, 'area': area, 'bedrooms': bedrooms,
    'bathrooms': bathrooms, 'age': age, 'location': location
})

print(f"shape: {df.shape}")
print(df.head(10))
print(f"\nprice stats:")
print(df['price'].describe())

# --- price distribution ---
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

axes[0, 0].hist(df['price'], bins=15, color='steelblue', alpha=0.7)
axes[0, 0].set_title('price distribution')
axes[0, 0].axvline(df['price'].median(), color='red', linestyle='--', label=f"median: ${df['price'].median():,.0f}")
axes[0, 0].legend()

# price by location
price_by_loc = df.groupby('location')['price'].mean()
axes[0, 1].bar(price_by_loc.index, price_by_loc.values, color=['coral', 'teal', 'mediumpurple'])
axes[0, 1].set_title('avg price by location')
axes[0, 1].set_ylabel('price ($)')

# scatter: area vs price
axes[1, 0].scatter(df['area'], df['price'], alpha=0.6, edgecolors='black', linewidth=0.5)
axes[1, 0].set_xlabel('area (sq ft)')
axes[1, 0].set_ylabel('price ($)')
axes[1, 0].set_title('area vs price')

# scatter: age vs price
axes[1, 1].scatter(df['age'], df['price'], alpha=0.6, color='coral', edgecolors='black', linewidth=0.5)
axes[1, 1].set_xlabel('age (years)')
axes[1, 1].set_ylabel('price ($)')
axes[1, 1].set_title('age vs price')

plt.tight_layout()
plt.savefig('house_prices_plots.png', dpi=120)
print("\nsaved house_prices_plots.png")

# --- correlation heatmap ---
plt.figure(figsize=(7, 5))
numeric_cols = ['price', 'area', 'bedrooms', 'bathrooms', 'age']
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('correlation matrix')
plt.tight_layout()
plt.savefig('house_prices_correlation.png', dpi=120)
print("saved house_prices_correlation.png")

# --- outlier detection using IQR ---
print("\n--- outlier check (IQR method) ---")
for col in ['price', 'area']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
    print(f"{col}: {len(outliers)} outliers found")
    if len(outliers) > 0:
        print(outliers[[col]].to_string(index=False))

# --- boxplot for price by location ---
plt.figure(figsize=(6, 4))
df.boxplot(column='price', by='location')
plt.title('price distribution by location')
plt.suptitle('')  # remove auto title
plt.ylabel('price ($)')
plt.tight_layout()
plt.savefig('house_prices_boxplot.png', dpi=120)
print("\nsaved house_prices_boxplot.png")

# interesting insight
print("\n--- interesting stuff ---")
print(f"area-price corr: {corr.loc['price', 'area']:.3f} (obvious, bigger = pricier)")
print(f"age-price corr:  {corr.loc['price', 'age']:.3f} (older = cheaper, but not always)")
print(f"bedrooms-price:  {corr.loc['price', 'bedrooms']:.3f}")
print("done.")
