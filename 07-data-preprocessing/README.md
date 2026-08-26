# data preprocessing practice

data preprocessing is 80% of ML work. these scripts cover every common preprocessing step.

## what's in here

| file | topic |
|------|-------|
| `01_handle_missing_values.py` | isnull, fillna, dropna, interpolate, KNN imputer |
| `02_encode_categorical.py` | LabelEncoder, OneHotEncoder, ordinal, manual mapping |
| `03_feature_scaling.py` | MinMax, Standard, Robust scalers + manual impl |
| `04_train_test_split.py` | manual split, stratified split, random state |
| `05_handle_imbalanced_data.py` | undersampling, oversampling, SMOTE, class weights |
| `06_outlier_detection.py` | IQR, Z-score, isolation forest |
| `07_text_preprocessing.py` | lowercasing, stopwords, stemming, lemmatization |
| `08_pipeline_building.py` | sklearn Pipeline, ColumnTransformer, custom transformers |

## the pipeline one is important

it's how you productionize preprocessing so you don't data leak. always fit scalers/encoders on train only, then transform test. pipelines enforce this automatically.

## how to use

```bash
pip install pandas numpy scikit-learn nltk
python 01_handle_missing_values.py
```

each file is standalone. run them in order if you're learning, or jump to whichever topic you need.

## note

these use inline sample data so you don't need any external datasets. once you're comfortable, swap in your own data and see what breaks (something always breaks).
