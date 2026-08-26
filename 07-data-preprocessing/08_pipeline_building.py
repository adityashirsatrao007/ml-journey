import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# sample dataset with mixed types and missing values
np.random.seed(42)
n = 200
data = {
    'age': np.random.choice([25, 30, 35, 40, np.nan, 45, 50], n),
    'salary': np.random.choice([50000, 60000, 75000, np.nan, 90000, 120000], n),
    'city': np.random.choice(['NYC', 'LA', 'Chicago', None], n),
    'department': np.random.choice(['IT', 'HR', 'Sales', 'Engineering'], n),
    'experience': np.random.choice([1, 3, 5, 8, 10, np.nan, 15], n),
    'target': np.random.choice([0, 1], n, p=[0.7, 0.3])
}

df = pd.DataFrame(data)
print("=== dataset ===")
print(df.head(10))
print(f"\nmissing values:\n{df.isnull().sum()}")

# ---- why pipelines matter ----
print("\n--- why pipelines ---")
print("problem: if you fit scaler on full data before split → data leak!")
print("pipeline ensures fit only on training data, transform on test")

# ---- defining preprocessing for numeric and categorical ----
numeric_features = ['age', 'salary', 'experience']
categorical_features = ['city', 'department']

# numeric pipeline: impute → scale
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# categorical pipeline: impute → onehot
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# combine both with ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# ---- full pipeline: preprocess → model ----
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# split data
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\ntrain: {len(X_train)}, test: {len(X_test)}")

# fit pipeline on train, predict on test
full_pipeline.fit(X_train, y_train)
y_pred = full_pipeline.predict(X_test)
print(f"accuracy: {accuracy_score(y_test, y_pred):.4f}")

# ---- custom transformer ----
print("\n--- custom transformer ---")

# custom transformer must have fit() and transform() methods
class OutlierClipper:
    def __init__(self, lower_percentile=1, upper_percentile=99):
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.lower_bounds = None
        self.upper_bounds = None
    
    def fit(self, X, y=None):
        self.lower_bounds = np.percentile(X, self.lower_percentile, axis=0)
        self.upper_bounds = np.percentile(X, self.upper_percentile, axis=0)
        return self
    
    def transform(self, X):
        X_clipped = np.clip(X, self.lower_bounds, self.upper_bounds)
        return X_clipped

# another custom transformer
class FeatureEngineer:
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = np.array(X)
        if X.shape[1] >= 2:
            # create interaction feature
            X = np.column_stack([X, X[:, 0] * X[:, 1]])
        return X

# enhanced pipeline with custom transformers
enhanced_numeric = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('clipper', OutlierClipper(lower_percentile=1, upper_percentile=99)),
    ('scaler', StandardScaler())
])

enhanced_preprocessor = ColumnTransformer(
    transformers=[
        ('num', enhanced_numeric, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

enhanced_pipeline = Pipeline(steps=[
    ('preprocessor', enhanced_preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

enhanced_pipeline.fit(X_train, y_train)
y_pred_enhanced = enhanced_pipeline.predict(X_test)
print(f"enhanced accuracy: {accuracy_score(y_test, y_pred_enhanced):.4f}")

# ---- accessing pipeline steps ----
print("\n--- accessing pipeline steps ---")
# you can peek at intermediate results
X_train_processed = enhanced_pipeline.named_steps['preprocessor'].transform(X_train)
print(f"processed shape: {X_train_processed.shape}")

# get feature names after preprocessing
cat_encoder = enhanced_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']
cat_features = cat_encoder.get_feature_names_out(categorical_features).tolist()
all_features = numeric_features + cat_features
print(f"feature names: {all_features}")

# ---- separate preprocessing (when you need processed data) ----
print("\n--- using preprocessor alone ---")
preprocessor_only = Pipeline(steps=[
    ('num', numeric_transformer),
    ('cat', categorical_transformer)
])

# use ColumnTransformer separately
ct_only = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train_ct = ct_only.fit_transform(X_train)
X_test_ct = ct_only.transform(X_test)
print(f"separate preprocess - train shape: {X_train_ct.shape}")

# ---- dump and load pipeline ----
print("\n--- saving pipeline ---")
print("import joblib")
print("joblib.dump(full_pipeline, 'model_pipeline.pkl')")
print("loaded = joblib.load('model_pipeline.pkl')")
print("loaded.predict(new_data)  # includes all preprocessing!")

# ---- common mistakes ----
print("\n--- common mistakes ---")
print("1. fitting preprocessor on full data before split → data leak")
print("2. not using Pipeline → forgetting preprocessing on new data")
print("3. using fit_transform on test set → should only use transform")
print("4. not handling unknown categories in OneHotEncoder")
print("5. custom transformer not returning self from fit()")

# TODO: try FunctionTransformer for simple numpy operations in pipeline
# TODO: experiment with FeatureUnion for parallel feature processing
# TODO: look into sklearn's make_column_selector for dynamic column selection
