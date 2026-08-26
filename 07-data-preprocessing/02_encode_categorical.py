import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# sample data
data = {
    'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve', 'Frank', 'Grace', 'Hank'],
    'gender': ['F', 'M', 'M', 'F', 'F', 'M', 'F', 'M'],
    'city': ['NYC', 'LA', 'NYC', 'Chicago', 'LA', 'Chicago', 'NYC', 'LA'],
    'education': ['high_school', 'bachelors', 'masters', 'phd', 'bachelors', 'masters', 'phd', 'high_school'],
    'rating': ['low', 'medium', 'high', 'medium', 'high', 'low', 'medium', 'high']
}

df = pd.DataFrame(data)
print("=== original data ===")
print(df)

# ---- method 1: LabelEncoder (for binary / ordinal) ----
print("\n--- LabelEncoder ---")
le = LabelEncoder()
df['gender_encoded'] = le.fit_transform(df['gender'])
print(f"gender mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
print(df[['gender', 'gender_encoded']])

# ---- method 2: manual mapping (ordinal data) ----
print("\n--- manual ordinal mapping ---")
rating_map = {'low': 0, 'medium': 1, 'high': 2}
education_map = {'high_school': 0, 'bachelors': 1, 'masters': 2, 'phd': 3}

df['rating_ordinal'] = df['rating'].map(rating_map)
df['education_ordinal'] = df['education'].map(education_map)
print(df[['rating', 'rating_ordinal', 'education', 'education_ordinal']])

# why manual? because LabelEncoder doesn't know that phd > masters > bachelors
# it just assigns alphabetical order which is WRONG for ordinal data
# always use manual mapping when there's a natural order

# ---- method 3: OneHotEncoder (for nominal data) ----
print("\n--- OneHotEncoder ---")
ohe = OneHotEncoder(sparse_output=False, drop='first')  # drop first to avoid dummy variable trap
city_encoded = ohe.fit_transform(df[['city']])
city_df = pd.DataFrame(city_encoded, columns=ohe.get_feature_names_out(['city']))
print(f"city categories: {ohe.categories_}")
print(city_df)

# ---- method 4: pandas get_dummies (quickest way) ----
print("\n--- get_dummies (pandas) ---")
df_dummies = pd.get_dummies(df[['city', 'gender']], drop_first=True)
print(df_dummies)

# ---- method 5: manual one-hot with numpy ----
print("\n--- manual one-hot ---")
cities = df['city'].unique()
city_to_idx = {c: i for i, c in enumerate(cities)}
one_hot = np.zeros((len(df), len(cities)))
for i, city in enumerate(df['city']):
    one_hot[i, city_to_idx[city]] = 1

print(f"city index: {city_to_idx}")
print(one_hot)

# ---- when to use what ----
print("\n--- quick guide ---")
print("LabelEncoder: binary categories (yes/no, M/F)")
print("manual mapping: ordinal data (low/medium/high, education levels)")
print("OneHotEncoder: nominal data with no order (city, color, country)")
print("get_dummies: same as OneHot but quicker for exploration")

# common mistake: using LabelEncoder on nominal data like city
# it assigns 0,1,2 and the model thinks city 2 > city 0
# which is nonsense. use OneHot for anything without order

# TODO: try target encoding for high-cardinality features (like zip codes)
# TODO: look into BinaryEncoder as a middle ground between label and onehot
