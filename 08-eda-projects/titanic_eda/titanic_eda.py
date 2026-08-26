import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# tiny titanic dataset - 50 rows, enough to play with
np.random.seed(42)
n = 50

# generating rough proportions that match what we know about titanic
pclass = np.random.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
sex = np.random.choice(['male', 'female'], size=n, p=[0.65, 0.35])

# age distribution - mostly adults, some kids
age = np.clip(np.random.normal(30, 12, n), 1, 70).round(1)

# fare correlates with class a bit
fare = np.where(pclass == 1, np.random.normal(80, 30, n),
       np.where(pclass == 2, np.random.normal(25, 10, n),
                np.random.normal(12, 5, n)))
fare = np.clip(fare, 5, 300).round(2)

# survived: women survive more, higher class survives more
survived = np.zeros(n, dtype=int)
for i in range(n):
    prob = 0.2  # base survival rate
    if sex[i] == 'female':
        prob += 0.45  # women way more likely to survive
    if pclass[i] == 1:
        prob += 0.2
    elif pclass[i] == 2:
        prob += 0.1
    survived[i] = 1 if np.random.random() < prob else 0

embarked = np.random.choice(['S', 'C', 'Q'], size=n, p=[0.7, 0.2, 0.1])

df = pd.DataFrame({
    'survived': survived, 'pclass': pclass, 'sex': sex,
    'age': age, 'fare': fare, 'embarked': embarked
})

print(f"shape: {df.shape}")
print(df.head(10))
print(f"\nsurvival rate: {df['survived'].mean():.2%}")

# --- survival by gender ---
print("\n--- survival by gender ---")
print(df.groupby('sex')['survived'].mean())

# --- survival by class ---
print("\n--- survival by class ---")
print(df.groupby('pclass')['survived'].mean())

# --- age distribution by survival ---
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].hist([df[df['survived']==1]['age'], df[df['survived']==0]['age']],
                bins=15, label=['survived', 'died'], alpha=0.7)
axes[0, 0].set_title('age distribution by survival')
axes[0, 0].legend()

# fare distribution
axes[0, 1].hist(df['fare'], bins=15, color='steelblue', alpha=0.7)
axes[0, 1].set_title('fare distribution')
axes[0, 1].axvline(df['fare'].median(), color='red', linestyle='--', label='median')
axes[0, 1].legend()

# survival by gender bar chart
surv_by_sex = df.groupby('sex')['survived'].mean()
axes[1, 0].bar(surv_by_sex.index, surv_by_sex.values, color=['coral', 'teal'])
axes[1, 0].set_title('survival rate by gender')
axes[1, 0].set_ylabel('survival rate')

# survival by class
surv_by_class = df.groupby('pclass')['survived'].mean()
axes[1, 1].bar(surv_by_class.index.astype(str), surv_by_class.values, color='mediumpurple')
axes[1, 1].set_title('survival rate by class')
axes[1, 1].set_ylabel('survival rate')

plt.tight_layout()
plt.savefig('titanic_plots.png', dpi=120)
print("\nsaved titanic_plots.png")

# correlation heatmap
plt.figure(figsize=(6, 4))
numeric_df = df[['survived', 'pclass', 'age', 'fare']]
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('correlation heatmap')
plt.tight_layout()
plt.savefig('titanic_correlation.png', dpi=120)
print("saved titanic_correlation.png")

# quick observations
print("\n--- quick observations ---")
print(f"female survival: {df[df['sex']=='female']['survived'].mean():.2%}")
print(f"male survival:   {df[df['sex']=='male']['survived'].mean():.2%}")
print(f"1st class survival: {df[df['pclass']==1]['survived'].mean():.2%}")
print(f"3rd class survival: {df[df['pclass']==3]['survived'].mean():.2%}")
print("done.")
